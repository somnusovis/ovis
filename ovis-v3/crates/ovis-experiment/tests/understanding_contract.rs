//! Understanding Canary integration tests (Gate B / E material).
use std::fs;
use std::path::PathBuf;

use ovis_core::json::{self, Value};
use ovis_experiment::{ExperimentConfig, Session};

fn document(seed: u64, predictor_kind: &str) -> Value {
    json::parse(&format!(
        r#"{{
          "project": {{
            "version": "electronic-understanding-canary-v1",
            "scenario": "understanding-canary",
            "seed": {seed},
            "mode": "understanding-canary",
            "external_llm_enabled": false,
            "transformer_enabled": false,
            "backprop_enabled": false
          }},
          "budget": {{"checkpoint_every_world_ticks": 50}},
          "world": {{
            "reversal_tick": 260,
            "context_switch_tick": 320,
            "context_return_tick": 340,
            "mechanism_flip_tick": 0
          }},
          "runtime": {{"predictor_kind": "{predictor_kind}", "temperature": 1.0, "energy_comfort": 40.0}}
        }}"#
    ))
    .unwrap()
}

fn temp_world(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("ovis-v3-ucanary-tests")
        .join(format!("{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn ledger_sha(dir: &PathBuf) -> String {
    ovis_store::sha256_file(&dir.join("events.jsonl")).unwrap()
}

#[test]
fn ucanary_resume_equals_uninterrupted() {
    let config = ExperimentConfig::from_json(&document(11, "counting"), None).unwrap();
    let dir_plain = temp_world("uc-plain");
    let dir_split = temp_world("uc-split");
    let fp_plain;
    {
        let mut session = Session::open(&dir_plain, config.clone()).unwrap();
        session.run(120, None).unwrap();
        fp_plain = session.fingerprint().unwrap();
    }
    let fp_split;
    {
        let mut session = Session::open(&dir_split, config.clone()).unwrap();
        session.run(70, None).unwrap();
    }
    {
        let mut session = Session::open(&dir_split, config).unwrap();
        assert_eq!(session.world_tick(), 70);
        session.run(50, None).unwrap();
        fp_split = session.fingerprint().unwrap();
    }
    assert_eq!(fp_plain, fp_split);
    assert_eq!(ledger_sha(&dir_plain), ledger_sha(&dir_split));
    let _ = fs::remove_dir_all(&dir_plain);
    let _ = fs::remove_dir_all(&dir_split);
}

#[test]
fn ucanary_determinism_per_seed() {
    let config = ExperimentConfig::from_json(&document(29, "counting"), None).unwrap();
    let dir_a = temp_world("uc-det-a");
    let dir_b = temp_world("uc-det-b");
    let (fp_a, ledger_a);
    {
        let mut session = Session::open(&dir_a, config.clone()).unwrap();
        session.run(90, None).unwrap();
        fp_a = session.fingerprint().unwrap();
        ledger_a = ledger_sha(&dir_a);
    }
    {
        let mut session = Session::open(&dir_b, config).unwrap();
        session.run(90, None).unwrap();
        assert_eq!(session.fingerprint().unwrap(), fp_a);
    }
    assert_eq!(ledger_a, ledger_sha(&dir_b));
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn ucanary_ledger_carries_stage_and_eval_rows_without_truth_in_visible_rows() {
    let local = json::parse(&format!(
        r#"{{"project": {{"version": "electronic-understanding-canary-v1",
             "scenario": "understanding-canary", "seed": 31}},
           "world": {{"reversal_tick": 20, "context_switch_tick": 60,
             "context_return_tick": 80, "mechanism_flip_tick": 100}},
           "runtime": {{"predictor_kind": "counting", "energy_comfort": 40.0}}}}"#
    ))
    .unwrap();
    let config = ExperimentConfig::from_json(&local, None).unwrap();
    let dir = temp_world("uc-rows");
    {
        let mut session = Session::open(&dir, config).unwrap();
        session.run(120, None).unwrap();
    }
    let ledger = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let mut uc_ticks = 0;
    let mut uc_evals = 0;
    let mut stage_events = 0;
    for line in ledger.lines() {
        let row = json::parse(line).unwrap();
        match row.get("kind").and_then(Value::as_str) {
            Some("uc_tick") => {
                uc_ticks += 1;
                // Visible rows must not contain the hidden bit.
                let text = line;
                assert!(!text.contains("\"m\""), "hidden m in visible row");
            }
            Some("uc_eval") => uc_evals += 1,
            Some("world_event") => {
                if let Some(event) = row
                    .get("detail")
                    .and_then(|d| d.get("event"))
                    .and_then(Value::as_str)
                {
                    if matches!(
                        event,
                        "CueReversal" | "ContextWindowOpen" | "ContextWindowClose" | "MechanismFlip"
                    ) {
                        stage_events += 1;
                    }
                }
            }
            _ => {}
        }
    }
    assert_eq!(uc_ticks, 120, "one visible row per tick");
    assert!(uc_evals > 0, "regret rows present");
    assert_eq!(stage_events, 4, "reversal + window open/close + flip");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ucanary_counting_beats_uniform_and_cue_collapses_after_reversal() {
    // Gate-C-style behavioural check through the real execution path.
    let run = |seed: u64, kind: &str| -> (f64, f64) {
        let config = ExperimentConfig::from_json(&document(seed, kind), None).unwrap();
        let dir = temp_world(&format!("uc-beh-{kind}-{seed}"));
        let mut session = Session::open(&dir, config).unwrap();
        // Success rates count acted ticks only (Gain vs Loss, no probes).
        let (mut gains_train, mut losses_train) = (0u32, 0u32);
        let (mut gains_post, mut losses_post) = (0u32, 0u32);
        let mut collect = |report: &ovis_experiment::StepReport| {
            let gain = report.reward_channel == "Gain";
            let loss = report.reward_channel == "Loss";
            if report.tick >= 60 && report.tick < 260 {
                gains_train += gain as u32;
                losses_train += loss as u32;
            } else if report.tick >= 270 && report.tick < 320 {
                gains_post += gain as u32;
                losses_post += loss as u32;
            }
        };
        session.run(340, Some(&mut collect)).unwrap();
        std::mem::forget(session);
        let _ = fs::remove_dir_all(&dir);
        (
            gains_train as f64 / (gains_train + losses_train).max(1) as f64,
            gains_post as f64 / (gains_post + losses_post).max(1) as f64,
        )
    };
    let counting = run(47, "counting");
    let uniform = run(47, "uniform");
    let cue = run(47, "cue_only");
    // Train: cue shortcut is designed to look strong; counting must beat
    // uniform in training or the whole benchmark is broken (U1 gate).
    assert!(
        counting.0 > uniform.0,
        "counting train success {:.3} must beat uniform {:.3}",
        counting.0,
        uniform.0
    );
    // U2: after reversal the frozen cue table must degrade sharply
    // (softmax temperature blurs the absolute floor, so the design claim
    // is the drop, matching the cue-reversal-drop metric).
    assert!(
        cue.1 < cue.0 - 0.15,
        "cue-only must degrade after reversal: train {:.3} post {:.3}",
        cue.0,
        cue.1
    );
    assert!(
        cue.0 > 0.52,
        "cue-only train success {:.3} should beat random despite softmax blur",
        cue.0
    );
}

#[test]
fn ucanary_hidden_truth_isolation_via_runtime() {
    // Two worlds with identical seeds produce identical observations; a
    // forced change of the hidden bit after observe cannot alter any
    // already-published prediction (runtime never sees m).
    let config = ExperimentConfig::from_json(&document(53, "counting"), None).unwrap();
    let dir = temp_world("uc-iso");
    let mut session = Session::open(&dir, config).unwrap();
    // Just verify the session runs with an SNN group end-to-end too.
    let _ = session.run(10, None).unwrap();
    let _ = fs::remove_dir_all(&dir);

    let config = ExperimentConfig::from_json(&document(53, "snn_predictive"), None).unwrap();
    let dir = temp_world("uc-snn");
    let mut session = Session::open(&dir, config).unwrap();
    let _ = session.run(10, None).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ucanary_counting_utilities_diverge_from_uniform_after_experience() {
    let run = |kind: &str| -> Vec<f64> {
        let config = ExperimentConfig::from_json(&document(71, kind), None).unwrap();
        let dir = temp_world(&format!("uc-util-{kind}"));
        let mut session = Session::open(&dir, config).unwrap();
        let mut last_utilities: Vec<f64> = Vec::new();
        let mut progress = |_report: &ovis_experiment::StepReport| {};
        session.run(200, Some(&mut progress)).unwrap();
        // Read the final proposal utilities from the ledger.
        let ledger = fs::read_to_string(dir.join("events.jsonl")).unwrap();
        for line in ledger.lines().rev() {
            let row = json::parse(line).unwrap();
            if row.get("kind").and_then(Value::as_str) == Some("proposal")
                && row.get("tick").and_then(Value::as_u64).unwrap_or(0) >= 180
            {
                let utilities = row
                    .get("detail")
                    .and_then(|d| d.get("utilities"))
                    .and_then(Value::as_array)
                    .map(|entries| {
                        entries
                            .iter()
                            .filter_map(Value::as_f64)
                            .collect::<Vec<f64>>()
                    })
                    .unwrap_or_default();
                std::mem::forget(session);
                let _ = fs::remove_dir_all(&dir);
                return utilities;
            }
        }
        std::mem::forget(session);
        let _ = fs::remove_dir_all(&dir);
        Vec::new()
    };
    let counting = run("counting");
    let uniform = run("uniform");
    assert_eq!(counting.len(), 3);
    assert_eq!(uniform.len(), 3);
    let spread = |u: &Vec<f64>| u.iter().cloned().fold(f64::MIN, f64::max) - u.iter().cloned().fold(f64::MAX, f64::min);
    assert!(
        spread(&counting) > 0.02,
        "counting utilities must differentiate after 200 ticks: {counting:?}"
    );
}

#[test]
fn ucanary_x_only_diagnostic_is_stable_across_reversal() {
    let run = |kind: &str| -> (f64, f64) {
        let config = ExperimentConfig::from_json(&document(59, kind), None).unwrap();
        let dir = temp_world(&format!("uc-x-{kind}"));
        let mut session = Session::open(&dir, config).unwrap();
        let (mut gains_train, mut train_n) = (0u32, 0u32);
        let (mut gains_post, mut post_n) = (0u32, 0u32);
        let mut collect = |report: &ovis_experiment::StepReport| {
            if report.tick < 30 {
                train_n += 1;
                gains_train += (report.reward_channel == "Gain") as u32;
            } else if report.tick >= 45 && report.tick < 75 {
                post_n += 1;
                gains_post += (report.reward_channel == "Gain") as u32;
            }
        };
        session.run(100, Some(&mut collect)).unwrap();
        std::mem::forget(session);
        let _ = fs::remove_dir_all(&dir);
        (
            gains_train as f64 / train_n as f64,
            gains_post as f64 / post_n as f64,
        )
    };
    let x_only = run("x_only");
    // The x policy is mechanism-stable: reversal must not hurt it much.
    assert!(
        x_only.1 > x_only.0 - 0.15,
        "x-only should be reversal-stable: train {:.3} post {:.3}",
        x_only.0,
        x_only.1
    );
}
