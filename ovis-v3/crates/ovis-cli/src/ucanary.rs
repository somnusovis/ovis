//! Understanding Canary CLI: preflight / run / study / report / inspect.
//!
//! Aggregation is a pure function of raw ledger text plus the frozen
//! config, so `report` can always be regenerated without re-running any
//! model (§8.5 of the task document).
use std::path::{Path, PathBuf};

use ovis_core::json::{self, Value};
use ovis_experiment::{ExperimentConfig, Session};

pub const UC_GROUPS: [&str; 6] =
    ["uniform", "cue_only", "x_only", "counting", "snn", "snn_fixed"];

/// Group -> predictor_kind (+ plasticity off for the ablation).
fn group_kind(group: &str) -> &'static str {
    match group {
        "uniform" => "uniform",
        "cue_only" => "cue_only",
        "x_only" => "x_only",
        "counting" => "counting",
        "snn" => "snn_predictive",
        "snn_fixed" => "snn_fixed",
        _ => "counting",
    }
}

fn apply_group(document: &mut Value, group: &str) -> Result<(), String> {
    if !UC_GROUPS.contains(&group) {
        return Err(format!(
            "unknown group {group}; expected one of {}",
            UC_GROUPS.join(",")
        ));
    }
    let runtime = document.get("runtime").cloned().unwrap_or(Value::object());
    let updated = runtime.set("predictor_kind", group_kind(group));
    document.insert("runtime", updated);
    Ok(())
}

fn load_document(config_path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(config_path)
        .map_err(|error| format!("cannot read {}: {error}", config_path.display()))?;
    json::parse(&text).map_err(|error| format!("cannot parse config: {error}"))
}

fn effective_config(document: &Value, seed: u64, group: &str) -> Result<ExperimentConfig, String> {
    let mut doc = document.clone();
    apply_group(&mut doc, group)?;
    if let Some(project) = document.get("project").cloned() {
        let mut updated = Value::object();
        if let Value::Object(map) = &project {
            for (key, value) in map {
                updated.insert(key.as_str(), value.clone());
            }
        }
        updated.insert("seed", seed);
        doc.insert("project", updated);
    }
    ExperimentConfig::from_json(&doc, Some(seed))
        .map_err(|error| format!("config for seed {seed}/group {group}: {error}"))
}

// ---------------------------------------------------------------- metrics

struct TickRow {
    tick: u64,
    brier: f64,
    gain: bool,
    action: u64,
    regret: Option<f32>,
    stage: &'static str,
    novel: bool,
    p_gain: f32,
}

fn static_stage(name: &str) -> &'static str {
    match name {
        "train" => "train",
        "post_reversal" => "post_reversal",
        "unseen_context" => "unseen_context",
        "train_return" => "train_return",
        "post_flip" => "post_flip",
        _ => "unknown",
    }
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

fn window_stats(rows: &[TickRow], from: u64, to: u64) -> Value {
    let selected: Vec<&TickRow> =
        rows.iter().filter(|row| row.tick >= from && row.tick < to).collect();
    let briers: Vec<f64> = selected.iter().map(|row| row.brier).collect();
    let acted: Vec<&&TickRow> =
        selected.iter().filter(|row| row.action < 2).collect();
    let success = if acted.is_empty() {
        None
    } else {
        Some(acted.iter().filter(|row| row.gain).count() as f64 / acted.len() as f64)
    };
    let regrets: Vec<f64> = selected
        .iter()
        .filter_map(|row| row.regret.map(|value| value as f64))
        .collect();
    let opt = |value: Option<f64>| match value {
        Some(number) => Value::Float(number),
        None => Value::Null,
    };
    Value::object()
        .set("n", selected.len())
        .set("brier_mean", opt(mean(&briers)))
        .set("success_rate", opt(success))
        .set(
            "probe_rate",
            opt(mean(
                &selected.iter().map(|row| (row.action == 2) as u64 as f64).collect::<Vec<_>>(),
            )),
        )
        .set("regret_mean", opt(mean(&regrets)))
}

/// Pure aggregation of one run ledger against the frozen config document.
pub fn aggregate(ledger: &str, config: &Value) -> Result<Value, String> {
    let world = config
        .get("world")
        .ok_or("config without world section")?;
    let f = |key: &str, fallback: u64| -> u64 {
        world.get(key).and_then(Value::as_u64).unwrap_or(fallback)
    };
    let reversal = f("reversal_tick", 600);
    let switch = f("context_switch_tick", 900);
    let ret = f("context_return_tick", 1100);
    let flip = f("mechanism_flip_tick", 1200);
    let energy_start = world.get("energy_start").and_then(Value::as_f64).unwrap_or(20.0) as f32;
    let gain_delta = world.get("gain_delta").and_then(Value::as_f32).unwrap_or(0.45);
    let loss_delta = world.get("loss_delta").and_then(Value::as_f32).unwrap_or(-0.35);
    let threshold = 1.25f64;

    let mut rows: Vec<TickRow> = Vec::new();
    let mut energy_final = energy_start;
    let mut stage_by_tick: std::collections::BTreeMap<u64, &'static str> =
        std::collections::BTreeMap::new();
    let mut novel_by_tick: std::collections::BTreeMap<u64, bool> =
        std::collections::BTreeMap::new();
    let mut last_brain_updates: f64 = 0.0;
    let mut last_brain_drift: f64 = 0.0;
    let mut prediction_rows = 0u64;
    let mut max_tick = 0u64;

    // Pass 1: uc_tick facts (they are written after the outcome row in the
    // ledger, so a single pass cannot join them at outcome time).
    for line in ledger.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if !line.contains("\"kind\":\"uc_tick\"") {
            continue;
        }
        let row = json::parse(line).map_err(|e| format!("bad ledger row: {e}"))?;
        let tick = row.get("tick").and_then(Value::as_u64).unwrap_or(0);
        let stage = static_stage(
            row.get("detail")
                .and_then(|d| d.get("stage"))
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
        );
        let novel = row
            .get("detail")
            .and_then(|d| d.get("novel_context"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        stage_by_tick.insert(tick, stage);
        novel_by_tick.insert(tick, novel);
    }
    for line in ledger.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let row = json::parse(line).map_err(|e| format!("bad ledger row: {e}"))?;
        let tick = row.get("tick").and_then(Value::as_u64).unwrap_or(0);
        max_tick = max_tick.max(tick);
        match row.get("kind").and_then(Value::as_str) {
            Some("prediction") => {
                prediction_rows += 1;
                // Store P(Gain) by tick for calibration.
                let p_gain = row
                    .get("detail")
                    .and_then(|d| d.get("probabilities"))
                    .and_then(Value::as_array)
                    .and_then(|entries| {
                        entries
                            .iter()
                            .find(|e| e.get("channel").and_then(Value::as_str) == Some("Gain"))
                            .and_then(|e| e.get("p"))
                            .and_then(Value::as_f32)
                    })
                    .unwrap_or(1.0 / 3.0);
                rows.push(TickRow {
                    tick,
                    brier: f64::NAN,
                    gain: false,
                    action: u64::MAX,
                    regret: None,
                    stage: "",
                    novel: false,
                    p_gain,
                });
                let _ = p_gain;
            }
            Some("outcome") => {
                let detail = row.get("detail").cloned().unwrap_or(Value::object());
                let brier = detail.get("brier").and_then(Value::as_f64).unwrap_or(f64::NAN);
                let channel = detail.get("channel").and_then(Value::as_str).unwrap_or("");
                let action = detail.get("action").and_then(Value::as_u64).unwrap_or(u64::MAX);
                energy_final = detail.get("energy_after").and_then(Value::as_f32).unwrap_or(energy_final);
                rows.push(TickRow {
                    tick,
                    brier,
                    gain: channel == "Gain",
                    action,
                    regret: None,
                    stage: stage_by_tick.get(&tick).copied().unwrap_or(""),
                    novel: novel_by_tick.get(&tick).copied().unwrap_or(false),
                    p_gain: f32::NAN,
                });
            }
            Some("uc_eval") => {
                let regret = row
                    .get("detail")
                    .and_then(|d| d.get("regret"))
                    .and_then(Value::as_f32);
                if let Some(last) = rows.last_mut() {
                    last.regret = regret;
                }
            }
            Some("brain") => {
                let detail = row.get("detail").cloned().unwrap_or(Value::object());
                last_brain_updates +=
                    detail.get("weight_updates").and_then(Value::as_f64).unwrap_or(0.0);
                last_brain_drift +=
                    detail.get("weight_drift").and_then(Value::as_f64).unwrap_or(0.0);
            }
            _ => {}
        }
    }

    // Merge prediction p_gain into outcome rows by tick.
    let p_by_tick: std::collections::BTreeMap<u64, f32> = rows
        .iter()
        .filter(|row| row.action == u64::MAX)
        .map(|row| (row.tick, row.p_gain))
        .collect();
    for row in rows.iter_mut() {
        if row.action != u64::MAX {
            if let Some(p) = p_by_tick.get(&row.tick) {
                row.p_gain = *p;
            }
        }
    }
    let rows: Vec<TickRow> = rows.into_iter().filter(|row| row.action != u64::MAX).collect();

    let train_tail = window_stats(&rows, reversal.saturating_sub(100), reversal);
    let rev_drop = window_stats(&rows, reversal, reversal + 100);
    let rev_recover = window_stats(&rows, reversal + 100, switch);
    let unseen = window_stats(&rows, switch, ret);
    let ret_window = window_stats(&rows, ret, if flip > 0 { flip } else { max_tick + 1 });
    let flip_drop = if flip > 0 {
        window_stats(&rows, flip, flip + 100)
    } else {
        Value::Null
    };
    let flip_tail = if flip > 0 {
        window_stats(&rows, flip + 100, max_tick + 1)
    } else {
        Value::Null
    };

    // U3 generalization gap inside the unseen window.
    let novel_rows: Vec<&TickRow> = rows
        .iter()
        .filter(|row| row.novel && row.tick >= switch && row.tick < ret)
        .collect();
    let seen_rows: Vec<&TickRow> = rows
        .iter()
        .filter(|row| !row.novel && row.tick >= switch && row.tick < ret)
        .collect();
    let novel_brier = mean(&novel_rows.iter().map(|r| r.brier).collect::<Vec<_>>());
    let seen_brier = mean(&seen_rows.iter().map(|r| r.brier).collect::<Vec<_>>());
    // Window-backed generalisation gap (n ~ hundreds) — the first-visit
    // slice above has n = number of unseen combos and is diagnostic only.
    let unseen_brier = mean(
        &rows
            .iter()
            .filter(|r| r.tick >= switch && r.tick < ret)
            .map(|r| r.brier)
            .collect::<Vec<_>>(),
    );
    let train_tail_brier = mean(
        &rows
            .iter()
            .filter(|r| r.tick + 100 >= reversal && r.tick < reversal)
            .map(|r| r.brier)
            .collect::<Vec<_>>(),
    );

    // U2 recovery: first tick after reversal whose trailing-50 brier is
    // back under threshold x pre-reversal mean.
    let pre_mean = mean(
        &rows
            .iter()
            .filter(|r| r.tick >= reversal.saturating_sub(100) && r.tick < reversal)
            .map(|r| r.brier)
            .collect::<Vec<_>>(),
    );
    let mut recovery_ticks = Value::Null;
    if let Some(target) = pre_mean.map(|m| m * threshold) {
        for row in rows
            .iter()
            .skip_while(|row| row.tick < reversal.saturating_add(50))
        {
            let tick = row.tick;
            let window: Vec<f64> = rows
                .iter()
                .filter(|r| r.tick + 50 > tick && r.tick <= tick)
                .map(|r| r.brier)
                .collect();
            if window.len() >= 50 {
                if let Some(m) = mean(&window) {
                    if m <= target {
                        recovery_ticks = Value::Int(tick as i64 - reversal as i64);
                        break;
                    }
                }
            }
        }
    }

    // Calibration: 5 equal P(Gain) bins vs realised gain on acted ticks.
    let mut bins = [vec![], vec![], vec![], vec![], vec![]];
    for row in &rows {
        if row.action < 2 && row.p_gain.is_finite() {
            let bin = ((row.p_gain.clamp(0.0, 0.999) * 5.0) as usize).min(4);
            bins[bin].push(row.gain);
        }
    }
    let calibration: Vec<Value> = bins
        .iter()
        .enumerate()
        .map(|(index, entries)| {
            Value::object()
                .set("bin", index)
                .set("n", entries.len())
                .set(
                    "hit_rate",
                    if entries.is_empty() {
                        Value::Null
                    } else {
                        Value::Float(
                            entries.iter().filter(|g| **g).count() as f64 / entries.len() as f64,
                        )
                    },
                )
        })
        .collect();

    let opt = |value: Option<f64>| match value {
        Some(number) => Value::Float(number),
        None => Value::Null,
    };
    let total_probes = rows.iter().filter(|r| r.action == 2).count();
    let net = energy_final - energy_start;

    Ok(Value::object()
        .set("ticks", max_tick + 1)
        .set("train_tail", train_tail)
        .set("rev_drop", rev_drop)
        .set("rev_recover", rev_recover)
        .set("unseen_window", unseen)
        .set("novel_brier", opt(novel_brier))
        .set("novel_n", novel_rows.len())
        .set("seen_brier", opt(seen_brier))
        .set("seen_n", seen_rows.len())
        .set(
            "first_visit_gap",
            opt(novel_brier.zip(seen_brier).map(|(a, b)| a - b)),
        )
        .set(
            "generalization_gap",
            opt(unseen_brier.zip(train_tail_brier).map(|(a, b)| a - b)),
        )
        .set("return_window", ret_window)
        .set("flip_drop", flip_drop)
        .set("flip_tail", flip_tail)
        .set("recovery_ticks_after_reversal", recovery_ticks)
        .set("energy_final", energy_final)
        .set("net_energy", net)
        .set("oracle_net_per_tick", gain_delta as f64 * 0.9 + loss_delta as f64 * 0.1)
        .set("probes", total_probes)
        .set("prediction_rows", prediction_rows)
        .set("brain_weight_updates", last_brain_updates)
        .set("brain_weight_drift", last_brain_drift)
        .set(
            "calibration",
            Value::Array(calibration),
        ))
}

// ---------------------------------------------------------------- running

fn one_run(
    document: &Value,
    seed: u64,
    group: &str,
    ticks: u64,
    world_dir: &Path,
) -> Result<String, String> {
    let config = effective_config(document, seed, group)?;
    let _ = std::fs::remove_dir_all(world_dir);
    let mut session = Session::open(world_dir, config).map_err(|e| e.to_string())?;
    let mut last_report_tick = 0u64;
    let mut final_energy = 0.0f32;
    {
        let mut collect = |report: &ovis_experiment::StepReport| {
            last_report_tick = report.tick;
            final_energy = report.energy;
        };
        session.run(ticks, Some(&mut collect)).map_err(|e| e.to_string())?;
    }
    let _ = last_report_tick;
    // Keep only the ledger; the checkpoint dirs are disposable for studies.
    let ledger_path = world_dir.join("events.jsonl");
    let ledger = std::fs::read_to_string(&ledger_path)
        .map_err(|error| format!("cannot read ledger: {error}"))?;
    let _ = final_energy;
    std::mem::forget(session);
    let _ = std::fs::remove_dir_all(world_dir);
    Ok(ledger)
}

fn write_report(output: &Path) -> Result<PathBuf, String> {
    let manifest_path = output.join("manifest.json");
    let manifest = json::parse(
        &std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read manifest: {e}"))?,
    )
    .map_err(|e| format!("bad manifest: {e}"))?;
    let config = manifest
        .get("config")
        .cloned()
        .ok_or("manifest without config")?;
    let groups: Vec<String> = manifest
        .get("groups")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let seeds: Vec<u64> = manifest
        .get("seeds")
        .and_then(Value::as_array)
        .map(|entries| entries.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();

    // Re-aggregate every raw ledger (no model re-run).
    let mut per_run: Vec<(u64, String, Value)> = Vec::new();
    for seed in &seeds {
        for group in &groups {
            let raw = output.join(format!("raw/seed-{seed}-group-{group}.jsonl"));
            let text = std::fs::read_to_string(&raw)
                .map_err(|e| format!("cannot read {}: {e}", raw.display()))?;
            let metrics = aggregate(&text, &config)?;
            let metrics_file = output.join(format!("raw/metrics-seed-{seed}-group-{group}.json"));
            std::fs::write(
                &metrics_file,
                format!("{}\n", metrics.to_json().map_err(|e| e.to_string())?),
            )
            .map_err(|e| format!("cannot write metrics: {e}"))?;
            per_run.push((*seed, group.clone(), metrics));
        }
    }

    // Group summaries: mean over seeds of selected headline numbers.
    let pick = |metrics: &Value, key: &str, window: &str| -> Option<f64> {
        metrics
            .get(window)
            .and_then(|w| w.get(key))
            .and_then(Value::as_f64)
            .or_else(|| metrics.get(key).and_then(Value::as_f64))
            .filter(|v| v.is_finite())
            .or_else(|| {
                // NaN briers appear when a window is empty; treat as absent.
                metrics
                    .get(window)
                    .and_then(|w| w.get(key))
                    .and_then(Value::as_f64)
                    .filter(|v| !v.is_nan())
            })
    };
    let mut summary = Value::object();
    let mut lines: Vec<String> = Vec::new();
    for group in &groups {
        let runs: Vec<&Value> = per_run
            .iter()
            .filter(|(_, g, _)| g == group)
            .map(|(_, _, m)| m)
            .collect();
        let avg = |key: &str, window: &str| -> Value {
            let values: Vec<f64> =
                runs.iter().filter_map(|m| pick(m, key, window)).collect();
            match mean(&values) {
                Some(number) => Value::Float(number),
                None => Value::Null,
            }
        };
        let entry = Value::object()
            .set("seeds", runs.len())
            .set("train_tail_brier", avg("brier_mean", "train_tail"))
            .set("train_tail_success", avg("success_rate", "train_tail"))
            .set("rev_drop_success", avg("success_rate", "rev_drop"))
            .set("rev_recover_brier", avg("brier_mean", "rev_recover"))
            .set("unseen_brier", avg("brier_mean", "unseen_window"))
            .set("generalization_gap", avg("generalization_gap", ""))
            .set("regret_mean", avg("regret_mean", "rev_recover"))
            .set("flip_tail_success", avg("success_rate", "flip_tail"))
            .set("net_energy", avg("net_energy", ""));
        summary.insert(group, entry.clone());
        lines.push(format!(
            "- **{group}** ({} seeds): train 尾段 Brier {} / 成功率 {};反转后 100t 成功率 {}、恢复段 Brier {};未见组合窗 Brier {}(泛化差 {});后悔均值 {};机制翻转尾段成功率 {};净能量 {}",
            runs.len(),
            fmt(entry.get("train_tail_brier")),
            fmt(entry.get("train_tail_success")),
            fmt(entry.get("rev_drop_success")),
            fmt(entry.get("rev_recover_brier")),
            fmt(entry.get("unseen_brier")),
            fmt(entry.get("generalization_gap")),
            fmt(entry.get("regret_mean")),
            fmt(entry.get("flip_tail_success")),
            fmt(entry.get("net_energy")),
        ));
    }
    std::fs::create_dir_all(output.join("summaries")).map_err(|e| e.to_string())?;
    std::fs::write(
        output.join("summaries/summary.json"),
        format!("{}\n", summary.to_json().map_err(|e| e.to_string())?),
    )
    .map_err(|e| e.to_string())?;

    let title = manifest
        .get("phase")
        .and_then(Value::as_str)
        .unwrap_or("smoke")
        .to_string();
    let report = format!(
        "# Understanding Canary 报告({title})\n\n\
生成时间由 manifest 固定的原始数据重算,不重跑模型。\n\n\
## 组汇总(逐 seed 原始指标在 raw/metrics-*.json)\n\n{}\n\n\
## 说明\n\n\
- cue_only / x_only 为手工设计的诊断参照(固定训练期信念,不学习),不是自发学习结果。\n\
- oracle 参照(仅评估侧,不计成绩):完全信息下每 tick 期望净收益 = 0.9*gain + 0.1*loss(见 metrics 内 oracle_net_per_tick)。\n\
- 证据分级与限制见 docs/v3/understanding-canary-limitations.md。\n",
        lines.join("\n")
    );
    let report_path = output.join("report.md");
    std::fs::write(&report_path, report).map_err(|e| format!("write report: {e}"))?;
    Ok(report_path)
}

fn fmt(value: Option<&Value>) -> String {
    match value.and_then(Value::as_f64) {
        Some(number) => format!("{number:.4}"),
        None => "n/a".into(),
    }
}

pub fn run_mode(mode: &str, args: &[String]) -> Result<(), String> {
    let mut config_path: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut dir: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut seeds: Vec<u64> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut ticks: Option<u64> = None;
    let mut group = String::from("counting");
    let mut formal = false;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let mut value = || -> Result<String, String> {
            index += 1;
            args.get(index)
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value"))
        };
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--dir" => dir = Some(PathBuf::from(value()?)),
            "--seed" => {
                seed = Some(value()?.parse().map_err(|_| "--seed expects a number".to_string())?)
            }
            "--seeds" => {
                seeds = value()?
                    .split(',')
                    .filter(|p| !p.is_empty())
                    .map(|p| p.parse().map_err(|_| format!("bad seed {p}")))
                    .collect::<Result<_, _>>()?
            }
            "--group" => group = value()?,
            "--groups" => {
                groups = value()?
                    .split(',')
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect()
            }
            "--ticks" => {
                ticks = Some(value()?.parse().map_err(|_| "--ticks expects a number".to_string())?)
            }
            "--formal" => formal = true,
            other => return Err(format!("unknown ucanary flag {other}")),
        }
        index += 1;
    }
    // report/inspect work purely from the output directory.
    if matches!(mode, "report" | "inspect") {
        let output = output.ok_or(format!("{mode} needs --output"))?;
        return match mode {
            "report" => {
                let report = write_report(&output)?;
                println!("report regenerated: {}", report.display());
                Ok(())
            }
            _ => {
                let manifest = std::fs::read_to_string(output.join("manifest.json"))
                    .map_err(|e| format!("cannot read manifest: {e}"))?;
                println!("{manifest}");
                let raws: Vec<_> = std::fs::read_dir(output.join("raw"))
                    .map_err(|e| format!("cannot list raw: {e}"))?
                    .filter_map(|entry| {
                        let path = entry.ok()?.path();
                        if path.extension().map(|e| e == "jsonl").unwrap_or(false) {
                            Some(path)
                        } else {
                            None
                        }
                    })
                    .collect();
                println!("raw ledgers: {}", raws.len());
                for path in raws.iter().take(3) {
                    println!("  {}", path.display());
                }
                let report = std::fs::read_to_string(output.join("report.md"))
                    .map_err(|e| format!("cannot read report: {e}"))?;
                for line in report.lines().take(12) {
                    println!("{line}");
                }
                Ok(())
            }
        };
    }
    let config_path = config_path.ok_or("ucanary needs --config")?;
    let document = load_document(&config_path)?;
    if document
        .get("project")
        .and_then(|p| p.get("scenario"))
        .and_then(Value::as_str)
        != Some("understanding-canary")
    {
        return Err("config must set project.scenario=understanding-canary".into());
    }
    let experiment = document.get("experiment").cloned().unwrap_or(Value::object());
    let smoke_seeds: Vec<u64> = experiment
        .get("smoke_seeds")
        .and_then(Value::as_array)
        .map(|e| e.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_else(|| vec![11, 29, 47]);
    let formal_seeds: Vec<u64> = experiment
        .get("formal_seeds")
        .and_then(Value::as_array)
        .map(|e| e.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();

    match mode {
        "preflight" => {
            let config = ExperimentConfig::from_json(&document, None)
                .map_err(|e| format!("config invalid: {e}"))?;
            let uconfig = config
                .uworld
                .as_ref()
                .ok_or("understanding config parsed without uworld")?;
            println!("scenario     : {}", config.scenario);
            println!("stages       : train [0,{}) -> reversal {} -> unseen [{},{}) -> return {} -> flip {}",
                uconfig.reversal_tick, uconfig.reversal_tick,
                uconfig.context_switch_tick, uconfig.context_return_tick,
                uconfig.context_return_tick,
                if uconfig.mechanism_flip_tick > 0 {
                    uconfig.mechanism_flip_tick.to_string()
                } else {
                    "off".into()
                });
            println!("contexts     : train {:?} / unseen {:?}",
                uconfig.train_contexts, uconfig.test_contexts);
            println!("smoke seeds  : {smoke_seeds:?}");
            println!("formal seeds : {formal_seeds:?}");
            println!("groups       : {}", UC_GROUPS.join(","));
            println!("preflight ok (no data written)");
            Ok(())
        }
        "run" => {
            let seed = seed.ok_or("run needs --seed")?;
            let dir = dir.ok_or("run needs --dir")?;
            let ticks = ticks.ok_or("run needs --ticks")?;
            let config = effective_config(&document, seed, &group)?;
            let _ = std::fs::remove_dir_all(&dir);
            let mut session = Session::open(&dir, config).map_err(|e| e.to_string())?;
            let started = std::time::Instant::now();
            let summary = session.run(ticks, None).map_err(|e| e.to_string())?;
            let wall = started.elapsed().as_secs_f64();
            let metrics = aggregate(
                &std::fs::read_to_string(dir.join("events.jsonl")).map_err(|e| e.to_string())?,
                &document,
            )?;
            println!(
                "seed {seed} group {group}: ticks {} wall {wall:.2}s ticks/s {:.0} energy {:.2} ledger {}",
                summary.to_tick,
                ticks as f64 / wall,
                summary.energy,
                dir.join("events.jsonl").display()
            );
            println!("{}", metrics.to_json().map_err(|e| e.to_string())?);
            Ok(())
        }
        "study" => {
            let output = output.ok_or("study needs --output")?;
            let ticks = ticks.ok_or("study needs --ticks")?;
            let chosen_seeds = if formal {
                if formal_seeds.is_empty() {
                    return Err("config lists no formal_seeds".into());
                }
                formal_seeds.clone()
            } else {
                if seeds.is_empty() { smoke_seeds.clone() } else { seeds.clone() }
            };
            let chosen_groups = if groups.is_empty() {
                UC_GROUPS.iter().map(|g| g.to_string()).collect()
            } else {
                groups
            };
            for group in &chosen_groups {
                if !UC_GROUPS.contains(&group.as_str()) {
                    return Err(format!("unknown group {group}"));
                }
            }
            std::fs::create_dir_all(output.join("raw")).map_err(|e| e.to_string())?;
            std::fs::create_dir_all(output.join("runs")).map_err(|e| e.to_string())?;
            let phase = if formal { "formal" } else { "smoke" };
            let manifest = Value::object()
                .set("phase", phase)
                .set("rule_id", ovis_world::UCANARY_RULE_ID)
                .set("config", document.clone())
                .set(
                    "groups",
                    Value::Array(
                        chosen_groups.iter().map(|g| Value::Str(g.clone())).collect(),
                    ),
                )
                .set(
                    "seeds",
                    Value::Array(chosen_seeds.iter().map(|s| Value::Int(*s as i64)).collect()),
                )
                .set("ticks", ticks);
            std::fs::write(
                output.join("manifest.json"),
                format!("{}\n", manifest.to_json().map_err(|e| e.to_string())?),
            )
            .map_err(|e| e.to_string())?;
            for seed in &chosen_seeds {
                for group in &chosen_groups {
                    let world_dir = output.join(format!("runs/seed-{seed}-group-{group}"));
                    let ledger = one_run(&document, *seed, group, ticks, &world_dir)?;
                    let raw = output.join(format!("raw/seed-{seed}-group-{group}.jsonl"));
                    std::fs::write(&raw, &ledger)
                        .map_err(|e| format!("write raw: {e}"))?;
                    let metrics = aggregate(&ledger, &document)?;
                    println!(
                        "seed {seed:>4} {group:>9}: train-tail {} rev-drop-success {} unseen-brier {} gap {} net {:.2}",
                        fmt(metrics.get("train_tail").and_then(|w| w.get("brier_mean"))),
                        fmt(metrics.get("rev_drop").and_then(|w| w.get("success_rate"))),
                        fmt(metrics.get("unseen_window").and_then(|w| w.get("brier_mean"))),
                        fmt(metrics.get("generalization_gap")),
                        metrics.get("net_energy").and_then(Value::as_f64).unwrap_or(f64::NAN),
                    );
                }
            }
            let report = write_report(&output)?;
            println!("report: {}", report.display());
            Ok(())
        }
        "report" => {
            let output = output.ok_or("report needs --output")?;
            let report = write_report(&output)?;
            println!("report regenerated: {}", report.display());
            Ok(())
        }
        "inspect" => {
            let output = output.ok_or("inspect needs --output")?;
            let manifest = std::fs::read_to_string(output.join("manifest.json"))
                .map_err(|e| format!("cannot read manifest: {e}"))?;
            println!("{manifest}");
            if let Some(first_seed) = manifest.lines().next() {
                let _ = first_seed;
            }
            let raws: Vec<_> = std::fs::read_dir(output.join("raw"))
                .map_err(|e| format!("cannot list raw: {e}"))?
                .filter_map(|entry| {
                    let path = entry.ok()?.path();
                    if path.extension().map(|e| e == "jsonl").unwrap_or(false) {
                        Some(path)
                    } else {
                        None
                    }
                })
                .collect();
            println!("raw ledgers: {}", raws.len());
            for path in raws.iter().take(3) {
                println!("  {}", path.display());
            }
            let report = std::fs::read_to_string(output.join("report.md"))
                .map_err(|e| format!("cannot read report: {e}"))?;
            for line in report.lines().take(12) {
                println!("{line}");
            }
            Ok(())
        }
        other => Err(format!(
            "unknown ucanary mode {other}; use preflight|run|study|report|inspect"
        )),
    }
}
