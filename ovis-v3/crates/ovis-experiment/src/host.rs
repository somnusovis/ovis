//! Phase-9 host probing, std-only and honest about platform limits.
use std::path::Path;

use ovis_core::Result;

/// Resident set size in KiB, when the platform exposes it without external
/// crates.  Linux reads /proc/self/statm; Windows has no std path, so the
/// guard reports unavailability there instead of inventing a number.
pub fn rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = text.split_whitespace().next()?.parse().ok()?;
        Some(pages * 4)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

pub fn ledger_bytes(path: &Path) -> Result<u64> {
    Ok(path.metadata().map(|meta| meta.len()).unwrap_or(0))
}
