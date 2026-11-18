//! OVIS v3 spiking neural kernel (Phase 3: dynamics without learning).
//!
//! Event-driven adaptive-LIF network with sparse CSR connectivity.  This
//! crate is deliberately free of any plasticity rule; its acceptance
//! criterion is stable, reproducible spiking under fixed seeds, nothing more
//! ("has spikes" is not learning).
//!
//! Determinism notes:
//!
//! * The update loop is strictly sequential over neurons in index order and
//!   over microsteps; there is no concurrency.
//! * Decay factors are first-class configuration constants rather than
//!   derived from `exp(-dt/tau)` at runtime, so trajectories do not depend on
//!   platform `libm` differences.  The doc comments state the nominal
//!   time-constant interpretation for a 1 ms microstep.
//! * All arithmetic is IEEE f32 add/multiply/compare — bit-stable.
pub mod config;
pub mod network;

pub use config::{BrainConfig, PlasticityMode};
pub use network::{BrainSnapshot, Network, PopulationRanges, TickActivity, BRAIN_SNAPSHOT_SCHEMA};
