//! OVIS v3 canary world engine.
//!
//! The world is the single source of objective truth.  It owns the hidden
//! signal-to-productive-action mapping, the world RNG and the resource
//! ledger.  Organisms only ever receive [`ovis_core::observation::Observation`]
//! values and have proposals re-validated here before anything settles.
//!
//! Phase-1/2 canary (scenario "signal-action-result"): every tick the world
//! draws a true signal; the observation exposes a possibly noisy copy of it;
//! exactly one interaction slot per signal is productive.  The mapping is
//! redrawn once at `rule_shift_tick`, and the organism can only discover that
//! through post-shift outcomes.
pub mod config;
pub mod understanding;
pub mod world;

pub use config::WorldConfig;
pub use understanding::{UConfig, USnapshot, UWorld, VisibleTick, UCANARY_RULE_ID};
pub use world::{World, WorldEvent, WorldSnapshot};

pub const RULE_ID: &str = "electronic-substrate-3.0-eps";
pub const STORE_FORMAT: &str = "ovis-electronic-v3-eps";
pub const SNAPSHOT_SCHEMA: u32 = 1;
