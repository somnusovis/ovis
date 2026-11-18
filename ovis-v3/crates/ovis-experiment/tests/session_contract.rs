use std::fs;
use std::path::PathBuf;

use ovis_core::json::{self, Value};
use ovis_experiment::{ExperimentConfig, Session};

fn config_json(seed: u64, predictor: &str, checkpoint_every: u64, rule_shift_tick: u64) -> Value {
    json::parse(&format!(
        r#"{{
          "project": {{
            "version": "electronic-substrate-3.0-eps",
            "seed": {seed},
            "mode": "canary",
            "external_llm_enabled": false,
            "transformer_enabled": false,
            "backprop_enabled": false
          }},
          "budget": {{"checkpoint_every_world_ticks": {checkpoint_every}, "keep_checkpoints": 2}},
          "world": {{
            "num_signals": 4,
            "num_actions": 3,
            "noise_prob": 0.05,
            "reward_gain": 0.5,
            "penalty": 0.3,
            "action_cost": 0.05,
            "rest_gain": 0.15,
            "energy_start": 20.0,
            "energy_floor": 0.0,
            "rule_shift_tick": {rule_shift_tick},
            "observation_schema": 1,
            "outcome_schema": 1
          }},
          "runtime": {{
            "predictor_kind": "{predictor}",
            "temperature": 1.0,
            "max_experience": 1024,
            "score_window": 256
          }}
        }}"#
    ))
    .unwrap()
}

fn temp_world(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("ovis-v3-session-tests")
        .join(format!("{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn ledger_sha(dir: &PathBuf) -> String {
    ovis_store::sha256_file(&dir.join("events.jsonl")).unwrap()
}

#[test]
fn same_seed_full_determinism() {
    let config = ExperimentConfig::from_json(&config_json(11, "counting", 50, 0), None).unwrap();
    let dir_a = temp_world("det-a");
    let dir_b = temp_world("det-b");
    let (fp_a, ledger_a);
    {
        let mut session = Session::open(&dir_a, config.clone()).unwrap();
        session.run(120, None).unwrap();
        fp_a = session.fingerprint().unwrap();
        ledger_a = ledger_sha(&dir_a);
    }
    let fp_b;
    {
        let mut session = Session::open(&dir_b, config).unwrap();
        session.run(120, None).unwrap();
        fp_b = session.fingerprint().unwrap();
    }
    assert_eq!(fp_a, fp_b);
    assert_eq!(ledger_a, ledger_sha(&dir_b));
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn resume_equals_uninterrupted() {
    let config = ExperimentConfig::from_json(&config_json(29, "counting", 25, 0), None).unwrap();
    let dir_plain = temp_world("resume-plain");
    let dir_split = temp_world("resume-split");
    let fp_plain;
    {
        let mut session = Session::open(&dir_plain, config.clone()).unwrap();
        session.run(100, None).unwrap();
        fp_plain = session.fingerprint().unwrap();
    }
    let fp_split;
    {
        let mut session = Session::open(&dir_split, config.clone()).unwrap();
        session.run(60, None).unwrap();
        // Simulate a stop: dropping the session closes the store and lock.
    }
    {
        let mut session = Session::open(&dir_split, config).unwrap();
        assert_eq!(session.world_tick(), 60);
        session.run(40, None).unwrap();
        fp_split = session.fingerprint().unwrap();
    }
    assert_eq!(
        fp_plain, fp_split,
        "resumed world must match the uninterrupted one"
    );
    assert_eq!(
        ledger_sha(&dir_plain),
        ledger_sha(&dir_split),
        "resumed ledger must match the uninterrupted one"
    );
    let _ = fs::remove_dir_all(&dir_plain);
    let _ = fs::remove_dir_all(&dir_split);
}

#[test]
fn hard_kill_orphans_are_quarantined_on_recovery() {
    // Simulate a crash after ledger rows beyond the last checkpoint: the
    // recovery path must quarantine them and continue without double events.
    let config = ExperimentConfig::from_json(&config_json(31, "counting", 50, 0), None).unwrap();
    let dir_crash = temp_world("crash");
    let dir_plain = temp_world("crash-plain");
    {
        let mut session = Session::open(&dir_crash, config.clone()).unwrap();
        session.run(40, None).unwrap();
        // Simulate a hard kill: forget the session so the Drop safety net
        // cannot checkpoint, exactly like a dead process.  The lock file also
        // survives; the documented operator recovery is to remove it.
        std::mem::forget(session);
    }
    fs::remove_file(dir_crash.join("run-v3.lock")).unwrap();
    let orphan_file = dir_crash.join("events-orphans-after-0.jsonl");
    {
        let mut session = Session::open(&dir_crash, config).unwrap();
        assert!(orphan_file.exists());
        assert_eq!(session.world_tick(), 0);
        session.run(40, None).unwrap();
    }
    {
        let mut plain = Session::open(&dir_plain, ExperimentConfig::from_json(&config_json(31, "counting", 50, 0), None).unwrap()).unwrap();
        plain.run(40, None).unwrap();
    }
    // The recovered ledger (after quarantine) replays exactly 40 ticks of new
    // events, so its length matches the clean 40-tick run.
    let (crash_events, _) =
        ovis_store::Store::open_or_init(&dir_crash, &ExperimentConfig::from_json(&config_json(31, "counting", 50, 0), None).unwrap().identity()).unwrap().ledger_stats().unwrap();
    let (plain_events, _) =
        ovis_store::Store::open_or_init(&dir_plain, &ExperimentConfig::from_json(&config_json(31, "counting", 50, 0), None).unwrap().identity()).unwrap().ledger_stats().unwrap();
    assert_eq!(crash_events, plain_events);
    let _ = fs::remove_dir_all(&dir_crash);
    let _ = fs::remove_dir_all(&dir_plain);
}

#[test]
fn wrong_config_is_refused_on_existing_world() {
    let config = ExperimentConfig::from_json(&config_json(47, "uniform", 50, 0), None).unwrap();
    let dir = temp_world("refuse");
    {
        let mut session = Session::open(&dir, config).unwrap();
        session.run(10, None).unwrap();
    }
    let other = ExperimentConfig::from_json(&config_json(48, "uniform", 50, 0), None).unwrap();
    let outcome = Session::open(&dir, other);
    assert!(matches!(outcome, Err(ovis_core::OvisError::Identity(_))));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn checkpoint_cadence_and_retention() {
    let config = ExperimentConfig::from_json(&config_json(7, "uniform", 25, 0), None).unwrap();
    let dir = temp_world("cadence");
    {
        let mut session = Session::open(&dir, config).unwrap();
        session.run(100, None).unwrap();
        assert_eq!(session.world_tick(), 100);
        let summary = session.summary(0);
        assert_eq!(summary.last_checkpoint_tick, Some(100));
    }
    let names: Vec<String> = fs::read_dir(dir.join("checkpoints"))
        .unwrap()
        .filter_map(|entry| {
            let name = entry.unwrap().file_name();
            let name = name.to_string_lossy().into_owned();
            if name.ends_with(".json") {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    assert!(names.len() <= 2, "old checkpoints must be pruned");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rule_shift_reaches_ledger_as_world_event() {
    let config = ExperimentConfig::from_json(&config_json(13, "counting", 10, 30), None).unwrap();
    let dir = temp_world("shift");
    {
        let mut session = Session::open(&dir, config).unwrap();
        session.run(50, None).unwrap();
    }
    let ledger = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let shifts = ledger
        .lines()
        .filter(|line| line.contains("\"kind\":\"world_event\"") && line.contains("RuleShift"))
        .count();
    assert_eq!(shifts, 1, "exactly one rule shift at tick 30");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ledger_hides_no_hidden_truth_in_organism_visible_rows() {
    // The prediction/proposal/outcome rows the session writes must never
    // contain the hidden mapping; only evaluator-side world_event rows exist.
    let config = ExperimentConfig::from_json(&config_json(5, "counting", 10, 0), None).unwrap();
    let dir = temp_world("leak");
    {
        let mut session = Session::open(&dir, config).unwrap();
        session.run(20, None).unwrap();
    }
    let ledger = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    for line in ledger.lines() {
        let value = json::parse(line).unwrap();
        let keys = value.keys();
        for key in keys {
            assert!(
                !matches!(key, "mapping" | "hidden" | "truth" | "label"),
                "forbidden ledger key {key}"
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}
