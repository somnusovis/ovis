//! OVIS v3 persistence: identity-checked checkpoints and an append-only
//! evidence ledger.
//!
//! Guarantees (mirroring the v2.4 store contract):
//!
//! * A world directory is opened read-only until its identity file proves it
//!   belongs to this rule id, schema and config hash.  A foreign or legacy
//!   database is rejected before any write can happen.
//! * Checkpoints are written to a temp file and atomically renamed, with a
//!   SHA256 sidecar; the loader refuses tampered files.
//! * The event ledger is append-only.  On resume, events beyond the loaded
//!   checkpoint's `last_event_seq` describe a rolled-back timeline; they are
//!   quarantined into an orphan file instead of being deleted or replayed, so
//!   there is no double-learning and no silent evidence loss.
pub mod files;

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use ovis_core::json::{self, Value};
use ovis_core::{OvisError, Result};

pub use files::{atomic_write, sha256_bytes, sha256_file};

/// Names whose presence means this directory belongs to an older OVIS world
/// and must never be initialised or written by v3.
const LEGACY_FILENAMES: [&str; 4] = [
    "world.sqlite3",
    "world-v2.sqlite3",
    "world-v23.sqlite3",
    "world-v24.sqlite3",
];

const LOCK_NAME: &str = "run-v3.lock";
const IDENTITY_NAME: &str = "identity.json";
const LEDGER_NAME: &str = "events.jsonl";
const CURRENT_NAME: &str = "current.json";
pub const CHECKPOINT_DIR: &str = "checkpoints";
pub const STOP_FILE: &str = "stop-requested";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub format: String,
    pub schema: u32,
    pub rule_id: String,
    pub config_sha256: String,
}

impl Identity {
    pub fn to_value(&self) -> Value {
        Value::object()
            .set("format", self.format.as_str())
            .set("schema", self.schema)
            .set("rule_id", self.rule_id.as_str())
            .set("config_sha256", self.config_sha256.as_str())
    }

    pub fn from_value(value: &Value) -> Result<Identity> {
        let text = |key: &str| -> Result<String> {
            value
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| OvisError::Storage(format!("identity.{key} missing")))
        };
        Ok(Identity {
            format: text("format")?,
            schema: value
                .get("schema")
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Storage("identity.schema missing".into()))?
                as u32,
            rule_id: text("rule_id")?,
            config_sha256: text("config_sha256")?,
        })
    }
}

pub struct Store {
    directory: PathBuf,
    identity: Identity,
    next_seq: u64,
    keep_checkpoints: usize,
    lock: Option<File>,
}

impl Store {
    /// Open an existing world directory or create a fresh one.  The identity
    /// is verified read-only first; creation is refused for directories that
    /// contain anything but a matching identity file.
    pub fn open_or_init(directory: &Path, identity: &Identity) -> Result<Store> {
        for legacy in LEGACY_FILENAMES {
            if directory.join(legacy).exists() {
                return Err(OvisError::Identity(format!(
                    "directory contains legacy database {legacy}; v3 refuses to touch it"
                )));
            }
        }
        let identity_path = directory.join(IDENTITY_NAME);
        if identity_path.exists() {
            let text = fs::read_to_string(&identity_path)
                .map_err(|error| OvisError::Storage(format!("cannot read identity: {error}")))?;
            let existing = Identity::from_value(&json::parse(&text)?)?;
            if existing != *identity {
                return Err(OvisError::Identity(format!(
                    "existing world identity does not match this configuration \
                     (rule {} schema {} config {})",
                    existing.rule_id,
                    existing.schema,
                    &existing.config_sha256[..existing.config_sha256.len().min(8)]
                )));
            }
        } else {
            let mut foreign = false;
            if directory.exists() {
                for entry in fs::read_dir(directory).map_err(|error| {
                    OvisError::Storage(format!("cannot list directory: {error}"))
                })? {
                    let entry = entry.map_err(|error| {
                        OvisError::Storage(format!("cannot list directory: {error}"))
                    })?;
                    let name = entry.file_name();
                    if name.to_string_lossy() == LOCK_NAME {
                        continue;
                    }
                    foreign = true;
                    break;
                }
            } else {
                fs::create_dir_all(directory)?;
            }
            if foreign {
                return Err(OvisError::Identity(
                    "directory is not empty and has no v3 identity file".into(),
                ));
            }
            let text = identity.to_value().to_json()?;
            atomic_write(&identity_path, text.as_bytes())?;
        }

        fs::create_dir_all(directory.join(CHECKPOINT_DIR))?;
        let lock = acquire_lock(directory)?;
        let mut store = Store {
            directory: directory.to_path_buf(),
            identity: identity.clone(),
            next_seq: 1,
            keep_checkpoints: 2,
            lock: Some(lock),
        };
        store.next_seq = store.scan_ledger_len()? + 1;
        Ok(store)
    }

    /// How many recent checkpoint files to retain (>= 2 keeps the v2.x
    /// crash-rollback property: the previous good checkpoint survives).
    pub fn set_keep_checkpoints(&mut self, keep: usize) {
        self.keep_checkpoints = keep.max(2);
    }

    /// Highest seq currently in the ledger; used on open.
    fn scan_ledger_len(&self) -> Result<u64> {
        let path = self.directory.join(LEDGER_NAME);
        if !path.exists() {
            return Ok(0);
        }
        let mut max_seq = 0u64;
        for line in BufReader::new(File::open(&path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let value = json::parse(&line)?;
            let seq = value
                .get("seq")
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Storage("ledger line without seq".into()))?;
            if seq != max_seq + 1 {
                return Err(OvisError::Storage(format!(
                    "ledger seq gap: expected {} found {seq}",
                    max_seq + 1
                )));
            }
            max_seq = seq;
        }
        Ok(max_seq)
    }

    /// Quarantine ledger rows beyond the committed checkpoint, then continue
    /// numbering right after the committed seq.
    pub fn prepare_ledger(&mut self, committed_seq: u64) -> Result<()> {
        let path = self.directory.join(LEDGER_NAME);
        if !path.exists() {
            self.next_seq = committed_seq + 1;
            if committed_seq != 0 {
                return Err(OvisError::Storage(
                    "checkpoint references events that the ledger does not contain".into(),
                ));
            }
            return Ok(());
        }
        let mut kept: Vec<String> = Vec::new();
        let mut orphaned: Vec<String> = Vec::new();
        let mut expected = 1u64;
        for line in BufReader::new(File::open(&path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let value = json::parse(&line)?;
            let seq = value
                .get("seq")
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Storage("ledger line without seq".into()))?;
            if seq != expected {
                return Err(OvisError::Storage(format!(
                    "ledger seq gap: expected {expected} found {seq}"
                )));
            }
            expected += 1;
            if seq <= committed_seq {
                kept.push(line);
            } else {
                orphaned.push(line);
            }
        }
        if !orphaned.is_empty() {
            let orphan_path = self
                .directory
                .join(format!("events-orphans-after-{committed_seq}.jsonl"));
            let mut orphan_file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(orphan_path)?;
            for line in &orphaned {
                writeln!(orphan_file, "{line}")?;
            }
            let mut body = String::new();
            for line in &kept {
                body.push_str(line);
                body.push('\n');
            }
            atomic_write(&path, body.as_bytes())?;
        }
        self.next_seq = committed_seq + 1;
        Ok(())
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn append_event(&mut self, tick: u64, kind: &str, detail: &Value) -> Result<u64> {
        let seq = self.next_seq;
        let record = Value::object()
            .set("seq", seq)
            .set("tick", tick)
            .set("kind", kind)
            .set("detail", detail.clone());
        let line = record.to_json()?;
        let path = self.directory.join(LEDGER_NAME);
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(file, "{line}")?;
        file.flush()?;
        self.next_seq += 1;
        Ok(seq)
    }

    /// Write a checkpoint atomically and point `current.json` at it.
    pub fn save_checkpoint(
        &mut self,
        tick: u64,
        last_event_seq: u64,
        payload: &Value,
    ) -> Result<String> {
        let header = Value::object()
            .set("format", self.identity.format.as_str())
            .set("schema", self.identity.schema)
            .set("rule_id", self.identity.rule_id.as_str())
            .set("config_sha256", self.identity.config_sha256.as_str())
            .set("tick", tick)
            .set("last_event_seq", last_event_seq);
        let doc = Value::object()
            .set("header", header)
            .set("payload", payload.clone());
        let text = doc.to_json()?;
        let name = format!("chk-{tick:012}.json");
        let path = self.directory.join(CHECKPOINT_DIR).join(&name);
        atomic_write(&path, text.as_bytes())?;
        let digest = sha256_file(&path)?;
        atomic_write(
            &path.with_extension("sha256"),
            format!("{digest}  {name}\n").as_bytes(),
        )?;
        let pointer = Value::object()
            .set("file", name.as_str())
            .set("sha256", digest.as_str())
            .set("tick", tick);
        atomic_write(
            &self.directory.join(CURRENT_NAME),
            format!("{}\n", pointer.to_json()?).as_bytes(),
        )?;
        self.prune_checkpoints()?;
        Ok(digest)
    }

    fn prune_checkpoints(&self) -> Result<()> {
        let keep = self.keep_checkpoints;
        let dir = self.directory.join(CHECKPOINT_DIR);
        let mut names: Vec<String> = fs::read_dir(&dir)?
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let name = entry.file_name();
                let name = name.to_string_lossy().into_owned();
                if name.starts_with("chk-") && name.ends_with(".json") {
                    Some(name)
                } else {
                    None
                }
            })
            .collect();
        names.sort();
        while names.len() > keep {
            let victim = names.remove(0);
            let base = dir.join(&victim);
            fs::remove_file(&base)?;
            let sidecar = base.with_extension("sha256");
            if sidecar.exists() {
                fs::remove_file(sidecar)?;
            }
        }
        Ok(())
    }

    /// Load the current checkpoint after verifying identity and digest.
    pub fn load_checkpoint(&self) -> Result<(u64, u64, Value)> {
        let current_path = self.directory.join(CURRENT_NAME);
        let text = fs::read_to_string(&current_path)
            .map_err(|error| OvisError::Storage(format!("cannot read current.json: {error}")))?;
        let pointer = json::parse(text.trim())?;
        let name = pointer
            .get("file")
            .and_then(Value::as_str)
            .ok_or_else(|| OvisError::Storage("current.json without file".into()))?;
        let path = self.directory.join(CHECKPOINT_DIR).join(name);
        let digest = sha256_file(&path)?;
        let stated = pointer
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if digest != stated {
            return Err(OvisError::Storage(format!(
                "checkpoint {name} fails its SHA256 contract"
            )));
        }
        let text = fs::read_to_string(&path)?;
        let doc = json::parse(&text)?;
        let header = doc
            .get("header")
            .ok_or_else(|| OvisError::Storage("checkpoint without header".into()))?;
        let check = |field: &str, expected: &str| -> Result<()> {
            let found = header
                .get(field)
                .and_then(Value::as_str)
                .unwrap_or_default();
            if found != expected {
                return Err(OvisError::Identity(format!(
                    "checkpoint {field} mismatch: {found} != {expected}"
                )));
            }
            Ok(())
        };
        check("format", &self.identity.format)?;
        check("rule_id", &self.identity.rule_id)?;
        let schema = header
            .get("schema")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        if schema != self.identity.schema as u64 {
            return Err(OvisError::Identity(format!(
                "checkpoint schema mismatch: {schema} != {}",
                self.identity.schema
            )));
        }
        let config_sha = header
            .get("config_sha256")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if config_sha != self.identity.config_sha256 {
            return Err(OvisError::Identity("checkpoint config hash mismatch".into()));
        }
        let tick = header
            .get("tick")
            .and_then(Value::as_u64)
            .ok_or_else(|| OvisError::Storage("checkpoint without tick".into()))?;
        let last_event_seq = header
            .get("last_event_seq")
            .and_then(Value::as_u64)
            .ok_or_else(|| OvisError::Storage("checkpoint without last_event_seq".into()))?;
        let payload = doc
            .get("payload")
            .cloned()
            .ok_or_else(|| OvisError::Storage("checkpoint without payload".into()))?;
        Ok((tick, last_event_seq, payload))
    }

    pub fn has_checkpoint(&self) -> bool {
        self.directory.join(CURRENT_NAME).exists()
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Operator control: a stop file in the world directory asks a running
    /// process to save and exit cleanly.  Replaces signal handlers so the
    /// code stays portable and dependency-free.
    pub fn stop_requested(&self) -> bool {
        self.directory.join(STOP_FILE).exists()
    }

    pub fn clear_stop_request(&self) -> Result<()> {
        let path = self.directory.join(STOP_FILE);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Ledger summary for `inspect`.
    pub fn ledger_stats(&self) -> Result<(u64, u64)> {
        let path = self.directory.join(LEDGER_NAME);
        if !path.exists() {
            return Ok((0, 0));
        }
        let mut count = 0u64;
        let mut max_tick = 0u64;
        for line in BufReader::new(File::open(&path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let value = json::parse(&line)?;
            count += 1;
            max_tick = max_tick.max(value.get("tick").and_then(Value::as_u64).unwrap_or(0));
        }
        Ok((count, max_tick))
    }

    /// Read the last `limit` ledger events for inspection.
    pub fn tail_events(&self, limit: usize) -> Result<Vec<Value>> {
        let path = self.directory.join(LEDGER_NAME);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let mut ring: std::collections::VecDeque<Value> = std::collections::VecDeque::new();
        for line in BufReader::new(File::open(&path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if ring.len() == limit {
                ring.pop_front();
            }
            ring.push_back(json::parse(&line)?);
        }
        Ok(ring.into_iter().collect())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if let Some(lock) = self.lock.take() {
            drop(lock);
            let _ = fs::remove_file(self.directory.join(LOCK_NAME));
        }
    }
}

fn acquire_lock(directory: &Path) -> Result<File> {
    let path = directory.join(LOCK_NAME);
    match OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(file) => Ok(file),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(OvisError::Storage(format!(
                "world directory is locked by another process; remove {} if you are certain no v3 process owns it",
                path.display()
            )))
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> Identity {
        Identity {
            format: "ovis-electronic-v3-eps".into(),
            schema: 1,
            rule_id: "electronic-substrate-3.0-eps".into(),
            config_sha256: "ab".repeat(32),
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let base = std::env::temp_dir()
            .join("ovis-v3-store-tests")
            .join(format!("{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn init_refuses_legacy_databases() {
        let dir = temp_dir("legacy");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("world-v24.sqlite3"), b"legacy").unwrap();
        let before = fs::read(dir.join("world-v24.sqlite3")).unwrap();
        let error = match Store::open_or_init(&dir, &identity()) {
            Err(error) => error,
            Ok(_) => panic!("legacy database must be refused"),
        };
        assert!(matches!(error, OvisError::Identity(_)));
        assert_eq!(fs::read(dir.join("world-v24.sqlite3")).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn init_refuses_foreign_files() {
        let dir = temp_dir("foreign");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mystery.bin"), b"not ovis").unwrap();
        assert!(Store::open_or_init(&dir, &identity()).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn identity_mismatch_refused_without_writes() {
        let dir = temp_dir("mismatch");
        {
            let mut store = Store::open_or_init(&dir, &identity()).unwrap();
            store
                .append_event(0, "hello", &Value::object().set("x", 1u64))
                .unwrap();
        }
        let identity_text_before = fs::read_to_string(dir.join(IDENTITY_NAME)).unwrap();
        let other = Identity { rule_id: "other-rules".into(), ..identity() };
        let error = match Store::open_or_init(&dir, &other) {
            Err(error) => error,
            Ok(_) => panic!("mismatched identity must be refused"),
        };
        assert!(matches!(error, OvisError::Identity(_)));
        let identity_text_after = fs::read_to_string(dir.join(IDENTITY_NAME)).unwrap();
        assert_eq!(identity_text_before, identity_text_after);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_roundtrip_and_tamper_detection() {
        let dir = temp_dir("roundtrip");
        {
            let mut store = Store::open_or_init(&dir, &identity()).unwrap();
            store
                .save_checkpoint(7, 3, &Value::object().set("data", Value::array([1u64, 2, 3])))
                .unwrap();
        }
        {
            let store = Store::open_or_init(&dir, &identity()).unwrap();
            let (tick, seq, payload) = store.load_checkpoint().unwrap();
            assert_eq!((tick, seq), (7, 3));
            assert_eq!(
                payload.get("data").unwrap().as_array().unwrap().len(),
                3
            );
        }
        let pointer = json::parse(
            &fs::read_to_string(dir.join(CURRENT_NAME)).unwrap(),
        )
        .unwrap();
        let name = pointer.get("file").unwrap().as_str().unwrap().to_string();
        let path = dir.join(CHECKPOINT_DIR).join(&name);
        let text = fs::read_to_string(&path).unwrap();
        fs::write(&path, text.replace("\"data\"", "\"evil\"")).unwrap();
        let store = Store::open_or_init(&dir, &identity()).unwrap();
        assert!(store.load_checkpoint().is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_events_are_quarantined() {
        let dir = temp_dir("orphans");
        {
            let mut store = Store::open_or_init(&dir, &identity()).unwrap();
            let _ = store.append_event(0, "a", &Value::object()).unwrap();
            let _ = store.append_event(1, "b", &Value::object()).unwrap();
            store
                .save_checkpoint(1, 2, &Value::object().set("tick", 1u64))
                .unwrap();
            let _ = store.append_event(2, "c", &Value::object()).unwrap();
            let _ = store.append_event(3, "d", &Value::object()).unwrap();
        }
        {
            let mut store = Store::open_or_init(&dir, &identity()).unwrap();
            assert_eq!(store.next_seq(), 5);
            store.prepare_ledger(2).unwrap();
            assert_eq!(store.next_seq(), 3);
            let seq = store
                .append_event(2, "e", &Value::object())
                .unwrap();
            assert_eq!(seq, 3);
        }
        let orphan = dir.join("events-orphans-after-2.jsonl");
        assert!(orphan.exists());
        let orphan_text = fs::read_to_string(orphan).unwrap();
        assert!(orphan_text.contains("\"kind\":\"c\""));
        assert!(orphan_text.contains("\"kind\":\"d\""));
        let ledger = fs::read_to_string(dir.join(LEDGER_NAME)).unwrap();
        assert!(ledger.contains("\"kind\":\"a\""));
        assert!(ledger.contains("\"kind\":\"b\""));
        assert!(!ledger.contains("\"kind\":\"c\""));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ledger_gap_is_fatal() {
        let dir = temp_dir("gap");
        {
            let mut store = Store::open_or_init(&dir, &identity()).unwrap();
            let _ = store.append_event(0, "a", &Value::object()).unwrap();
        }
        let path = dir.join(LEDGER_NAME);
        let mut text = fs::read_to_string(&path).unwrap();
        text.push_str("{\"seq\":5,\"tick\":9,\"kind\":\"x\",\"detail\":{}}\n");
        fs::write(&path, text).unwrap();
        // The gap is caught at open time, before any state is trusted.
        let outcome = Store::open_or_init(&dir, &identity());
        assert!(matches!(outcome, Err(OvisError::Storage(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_file_control_roundtrip() {
        let dir = temp_dir("stop");
        {
            let store = Store::open_or_init(&dir, &identity()).unwrap();
            assert!(!store.stop_requested());
            fs::write(dir.join(STOP_FILE), b"stop").unwrap();
            assert!(store.stop_requested());
            store.clear_stop_request().unwrap();
            assert!(!store.stop_requested());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
