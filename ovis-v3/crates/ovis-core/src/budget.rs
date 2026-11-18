/// Hard resource envelope for one v3 world directory.
///
/// These are the Phase-1 bookkeeping limits; live RSS probing is Phase 9.
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetLimits {
    pub checkpoint_every_world_ticks: u64,
    pub keep_checkpoints: u32,
    pub max_events_in_memory: usize,
    pub soft_rss_mb: u32,
    pub hard_rss_mb: u32,
}

impl Default for BudgetLimits {
    fn default() -> Self {
        BudgetLimits {
            checkpoint_every_world_ticks: 100,
            keep_checkpoints: 2,
            max_events_in_memory: 10_000,
            soft_rss_mb: 1024,
            hard_rss_mb: 1800,
        }
    }
}
