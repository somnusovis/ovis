//! OVIS v3 experiment orchestration: the strict per-tick session.
pub mod config;
pub mod host;
pub mod session;

pub use config::ExperimentConfig;
pub use session::{RunSummary, Session, StepReport};
