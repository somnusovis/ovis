use std::path::PathBuf;

use ovis_core::json;
mod ucanary;

use ovis_experiment::{ExperimentConfig, Session};

/// OVIS v3 electronic-life experiment entry point.  Terminal-only by design.
///
/// Usage:
///   ovis-v3 init    --dir W --config C [--seed N]
///   ovis-v3 run     --dir W --config C [--seed N] [--ticks N] [--progress-every K]
///   ovis-v3 inspect --dir W --config C [--seed N]
///   ovis-v3 pause   --dir W          (writes a stop file for the running owner)
///   ovis-v3 study   --config C --ticks N --seeds A,B,C --groups A,B,...,H --output DIR
///   ovis-v3 ucanary <preflight|run|study|report|inspect> ...
struct Cli {
    command: String,
    dir: PathBuf,
    config: Option<PathBuf>,
    seed: Option<u64>,
    ticks: Option<u64>,
    progress_every: u64,
    seeds: Vec<u64>,
    predictors: Vec<String>,
    groups: Vec<String>,
    output: Option<PathBuf>,
}

fn parse_args() -> Result<Cli, String> {
    let mut arguments = std::env::args().skip(1);
    let command = arguments
        .next()
        .ok_or_else(|| usage())?;
    let mut dir: Option<PathBuf> = None;
    let mut config: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut progress_every: u64 = 100;
    let mut seeds: Vec<u64> = Vec::new();
    let mut predictors: Vec<String> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut output: Option<PathBuf> = None;
    while let Some(flag) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("flag {flag} needs a value\n{}", usage()))
        };
        match flag.as_str() {
            "--dir" => dir = Some(PathBuf::from(value()?)),
            "--config" => config = Some(PathBuf::from(value()?)),
            "--seed" => {
                seed = Some(value()?.parse().map_err(|_| "--seed expects a number".to_string())?)
            }
            "--ticks" => {
                ticks = Some(value()?.parse().map_err(|_| "--ticks expects a number".to_string())?)
            }
            "--progress-every" => {
                progress_every = value()?
                    .parse()
                    .map_err(|_| "--progress-every expects a number".to_string())?
            }
            "--seeds" => {
                seeds = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(|part| {
                        part.parse()
                            .map_err(|_| format!("--seeds part {part} is not a number"))
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--predictors" => {
                predictors = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--groups" => {
                groups = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--output" => output = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown flag {other}\n{}", usage())),
        }
    }
    Ok(Cli {
        command,
        dir: dir.unwrap_or_default(),
        config,
        seed,
        ticks,
        progress_every,
        seeds,
        predictors,
        groups,
        output,
    })
}

fn usage() -> String {
    "usage: ovis-v3 <init|run|inspect|pause|study> --dir W [--config C] [--seed N] \
     [--ticks N] [--progress-every K] | study --config C --ticks N --seeds A,B \
     --predictors uniform,counting --output DIR"
        .into()
}

fn load_config(path: &PathBuf, seed: Option<u64>) -> Result<ExperimentConfig, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read config {}: {error}", path.display()))?;
    let document = json::parse(&text)
        .map_err(|error| format!("cannot parse config {}: {error}", path.display()))?;
    ExperimentConfig::from_json(&document, seed).map_err(|error| error.to_string())
}

fn main() {
    match run() {
        Ok(()) => {}
        Err(message) => {
            eprintln!("ovis-v3: {message}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), String> {
    // `ucanary <mode> ...` takes raw arguments for its own sub-parser.
    let mut raw = std::env::args().skip(1);
    if raw.next().as_deref() == Some("ucanary") {
        let mode = raw.next().ok_or("ucanary needs a mode: preflight|run|study|report|inspect")?;
        let rest: Vec<String> = raw.collect();
        return ucanary::run_mode(&mode, &rest);
    }
    let cli = parse_args()?;
    match cli.command.as_str() {
        "init" if cli.dir.as_os_str().is_empty() => Err("--dir is required".into()),
        "run" if cli.dir.as_os_str().is_empty() => Err("--dir is required".into()),
        "inspect" if cli.dir.as_os_str().is_empty() => Err("--dir is required".into()),
        "pause" if cli.dir.as_os_str().is_empty() => Err("--dir is required".into()),
        "init" => {
            let config_path = cli.config.ok_or("init needs --config")?;
            let config = load_config(&config_path, cli.seed)?;
            let session = Session::open(&cli.dir, config.clone()).map_err(|e| e.to_string())?;
            println!("ovis-v3 world initialised");
            println!("  directory : {}", cli.dir.display());
            println!("  rule id   : {}", config.rule_id);
            println!("  seed      : {}", config.seed);
            println!("  config sha: {}", &config.config_hash()[..16]);
            println!("  tick      : {}", session.world_tick());
            Ok(())
        }
        "run" => {
            let config_path = cli.config.clone().ok_or("run needs --config")?;
            let config = load_config(&config_path, cli.seed)?;
            run_world(cli, config)
        }
        "inspect" => {
            let config_path = cli.config.clone().ok_or("inspect needs --config")?;
            let config = load_config(&config_path, cli.seed)?;
            run_inspect(cli, config)
        }
        "study" => run_study(cli),
        "pause" => {
            let stop = cli.dir.join(ovis_store::STOP_FILE);
            std::fs::write(&stop, b"stop\n")
                .map_err(|error| format!("cannot write {}: {error}", stop.display()))?;
            println!("stop requested; the owner process will save and exit: {}", cli.dir.display());
            Ok(())
        }
        other => Err(format!("unknown command {other}\n{}", usage())),
    }
}

fn run_world(cli: Cli, config: ExperimentConfig) -> Result<(), String> {
    let mut session = Session::open(&cli.dir, config.clone()).map_err(|e| e.to_string())?;
    session.clear_stop_request().map_err(|e| e.to_string())?;
    println!(
        "ovis-v3 run: resuming at tick {} (seed {}, mode {})",
        session.world_tick(),
        config.seed,
        config.mode
    );
    println!("  stop cleanly from another terminal: ovis-v3 pause --dir {}", cli.dir.display());

    let progress_every = cli.progress_every.max(1);
    let mut printed_from = session.world_tick();
    let mut executed = 0u64;
    let target = cli.ticks.unwrap_or(u64::MAX);
    while executed < target {
        if session.stop_requested() {
            println!("stop file observed; saving before exit");
            break;
        }
        let chunk = progress_every.min(target - executed);
        let mut progress = |report: &ovis_experiment::StepReport| {
            if report.tick + 1 - printed_from >= progress_every {
                printed_from = report.tick + 1;
                println!(
                    "tick {:>8}  energy {:7.3}  brier {:.4}  channel {}",
                    report.tick + 1,
                    report.energy,
                    report.brier,
                    report.reward_channel
                );
            }
        };
        session.run(chunk, Some(&mut progress)).map_err(|e| e.to_string())?;
        executed += chunk;
    }

    session.save_checkpoint().map_err(|e| e.to_string())?;
    session.clear_stop_request().map_err(|e| e.to_string())?;
    let summary = session.summary(session.world_tick() - executed);
    println!(
        "stopped at tick {} (executed {}), ledger events {}, energy {:.3}, window-brier {}",
        summary.to_tick,
        summary.ticks_executed,
        summary.ledger_events,
        summary.energy,
        summary
            .mean_brier_window
            .map(|value| format!("{value:.4}"))
            .unwrap_or_else(|| "n/a".into()),
    );
    Ok(())
}

fn run_inspect(cli: Cli, config: ExperimentConfig) -> Result<(), String> {
    let session = Session::open(&cli.dir, config.clone()).map_err(|e| e.to_string())?;
    let (events, max_tick) = session.store().ledger_stats().map_err(|e| e.to_string())?;
    println!("rule id      : {}", config.rule_id);
    println!("config sha   : {}", config.config_hash());
    println!("world tick   : {}", session.world_tick());
    println!("ledger       : {events} events, max tick {max_tick}");
    println!(
        "window brier : {}",
        session
            .mean_brier()
            .map(|value| format!("{value:.4}"))
            .unwrap_or_else(|| "n/a".into())
    );
    println!(
        "world metrics: {}",
        session.world_metrics().to_json().map_err(|e| e.to_string())?
    );
    let tail = session.store().tail_events(5).map_err(|e| e.to_string())?;
    for event in tail.iter().rev() {
        println!(
            "  seq {:>6} tick {:>8} {}",
            event.get("seq").and_then(|v| v.as_u64()).unwrap_or(0),
            event.get("tick").and_then(|v| v.as_u64()).unwrap_or(0),
            event.get("kind").and_then(|v| v.as_str()).unwrap_or("?"),
        );
    }
    Ok(())
}

/// Apply one experimental group's configuration transform to the document.
fn apply_group(document: &mut ovis_core::json::Value, group: &str) -> Result<(), String> {
    let kind = match group {
        "A" => "uniform",
        "B" => "counting",
        "C" => "snn_fixed",
        "D" => "snn_stdp",
        "E" => "snn_predictive",
        "F" => "snn_predictive",
        "G" => "snn_predictive",
        "H" => "snn_predictive",
        other => return Err(format!("unknown group {other}")),
    };
    let runtime = document.get("runtime").cloned().unwrap_or(ovis_core::json::Value::object());
    let with_kind = runtime.set("predictor_kind", kind);

    let replay_enabled = matches!(group, "F" | "G" | "H");
    let with_replay = with_kind.set(
        "replay",
        ovis_core::json::Value::object()
            .set("enabled", replay_enabled)
            .set("interval_ticks", 100u64)
            .set("items_per_interval", 2u64),
    );

    let affect = match group {
        "G" => ovis_core::json::Value::object()
            .set("enabled", true)
            .set("influence_action_selection", true)
            .set("influence_plasticity", false),
        "H" => ovis_core::json::Value::object()
            .set("enabled", true)
            .set("influence_action_selection", false)
            .set("influence_plasticity", false),
        _ => ovis_core::json::Value::object().set("enabled", false),
    };
    let with_affect = with_replay.set("affect", affect);
    document.insert("runtime", with_affect);
    Ok(())
}

fn run_study(cli: Cli) -> Result<(), String> {
    let config_path = cli.config.clone().ok_or("study needs --config")?;
    let ticks = cli.ticks.ok_or("study needs --ticks")?;
    let seeds = if cli.seeds.is_empty() { vec![11u64, 29, 47] } else { cli.seeds.clone() };
    let groups = if !cli.groups.is_empty() {
        cli.groups.clone()
    } else if !cli.predictors.is_empty() {
        cli.predictors.clone()
    } else {
        vec!["A".to_string(), "B".to_string()]
    };
    let output = cli.output.clone().ok_or("study needs --output")?;
    std::fs::create_dir_all(&output).map_err(|e| e.to_string())?;

    let document_text = std::fs::read_to_string(&config_path)
        .map_err(|error| format!("cannot read config {}: {error}", config_path.display()))?;
    let base_document = json::parse(&document_text)
        .map_err(|error| format!("cannot parse config: {error}"))?;

    let mut rows: Vec<ovis_core::json::Value> = Vec::new();
    for seed in &seeds {
        for group in &groups {
            let mut document = base_document.clone();
            apply_group(&mut document, group)?;
            if let Some(project) = document.get("project").cloned() {
                let mut updated = ovis_core::json::Value::object();
                if let ovis_core::json::Value::Object(map) = &project {
                    for (key, value) in map {
                        updated.insert(key.as_str(), value.clone());
                    }
                }
                updated.insert("seed", *seed);
                document.insert("project", updated);
            }
            let config = ExperimentConfig::from_json(&document, None)
                .map_err(|e| format!("config for seed {seed}/group {group}: {e}"))?;

            let world_dir = output.join(format!("worlds/seed-{seed}-group-{group}"));
            let _ = std::fs::remove_dir_all(&world_dir);
            let mut session = Session::open(&world_dir, config.clone())
                .map_err(|e| e.to_string())?;

            let rule_shift = config.world.rule_shift_tick;
            let mut briers: Vec<f64> = Vec::with_capacity(ticks as usize);
            let mut final_affect = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut replay_total = 0u32;
            let mut brain_rate: Option<f32> = None;
            let started = std::time::Instant::now();
            {
                let mut collect = |report: &ovis_experiment::StepReport| {
                    briers.push(report.brier);
                    final_affect = report.affect;
                    replay_total += report.replay;
                    brain_rate = report.brain_spikes;
                };
                session.run(ticks, Some(&mut collect)).map_err(|e| e.to_string())?;
            }
            let wall = started.elapsed().as_secs_f64();
            let fingerprint = session.fingerprint().map_err(|e| e.to_string())?;
            let summary = session.summary(0);
            std::mem::forget(session);  // study worlds are disposable
            let _ = std::fs::remove_dir_all(&world_dir);

            let mean = |slice: &[f64]| -> Option<f64> {
                if slice.is_empty() { None } else { Some(slice.iter().sum::<f64>() / slice.len() as f64) }
            };
            let warmup = (ticks as usize / 5).max(1);
            let tail = mean(&briers[(ticks as usize - warmup)..]);
            let overall = mean(&briers);
            let pre_shift = if rule_shift > 0 && rule_shift < ticks {
                mean(&briers[(rule_shift as usize - 100).max(warmup)..rule_shift as usize])
            } else { None };
            let post_shift = if rule_shift > 0 && rule_shift < ticks {
                let end = (rule_shift as usize + 100).min(ticks as usize);
                mean(&briers[rule_shift as usize..end])
            } else { None };
            let opt = |value: Option<f64>| match value {
                Some(number) => ovis_core::json::Value::Float(number),
                None => ovis_core::json::Value::Null,
            };

            rows.push(
                ovis_core::json::Value::object()
                    .set("seed", *seed)
                    .set("group", group.as_str())
                    .set("ticks", ticks)
                    .set("rule_shift_tick", rule_shift)
                    .set("brier_mean_overall", opt(overall))
                    .set("brier_mean_tail", opt(tail))
                    .set("brier_mean_preshift", opt(pre_shift))
                    .set("brier_mean_postshift", opt(post_shift))
                    .set("energy_final", summary.energy)
                    .set("replay_applications", replay_total)
                    .set(
                        "affect_final",
                        ovis_core::json::Value::object()
                            .set("valence", final_affect.0)
                            .set("arousal", final_affect.1)
                            .set("frustration", final_affect.2)
                            .set("relief", final_affect.3),
                    )
                    .set(
                        "brain_rate",
                        match brain_rate {
                            Some(value) => ovis_core::json::Value::Float(value as f64),
                            None => ovis_core::json::Value::Null,
                        },
                    )
                    .set("ticks_per_second", ticks as f64 / wall)
                    .set("wall_seconds", wall)
                    .set("fingerprint", fingerprint.as_str()),
            );
            println!(
                "seed {seed:>4} group {group}: overall {} tail {} pre {} post {} | energy {:.2} | replay {replay_total} | affect(v {:+.2} a {:.2} f {:.2}) | {:.0} t/s",
                overall.map(|v| format!("{v:.4}")).unwrap_or("n/a".into()),
                tail.map(|v| format!("{v:.4}")).unwrap_or("n/a".into()),
                pre_shift.map(|v| format!("{v:.4}")).unwrap_or("n/a".into()),
                post_shift.map(|v| format!("{v:.4}")).unwrap_or("n/a".into()),
                summary.energy,
                final_affect.0,
                final_affect.1,
                final_affect.2,
                ticks as f64 / wall,
            );
        }
    }

    let mut jsonl = String::new();
    for row in &rows {
        jsonl.push_str(&row.to_json().map_err(|e| e.to_string())?);
        jsonl.push('\n');
    }
    let results = output.join("results.jsonl");
    std::fs::write(&results, jsonl.as_bytes())
        .map_err(|error| format!("cannot write {}: {error}", results.display()))?;
    println!("results: {}", results.display());
    Ok(())
}

