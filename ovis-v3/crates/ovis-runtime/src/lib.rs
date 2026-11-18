//! OVIS v3 organism runtime.
//!
//! One central, traceable `OrganismRuntime::step` owns every state update of
//! the organism for a tick.  Phase 1 ships the fixed uniform policy and a
//! fixed-prior predictor; later phases replace the internals without changing
//! the ordering contract:
//!
//! 1. receive observation, 2. encode, 3. neural microsteps (phase 3),
//! 4. latent state, 5. memory context, 6. predict, 7. error on last
//! prediction, 8. needs, 9. affect, 10-13. candidate/value/compete,
//! 14. return proposal.  Outcome learning happens in `observe_outcome` only
//! after the world settles, and scoring precedes any update.
pub mod affect;
pub mod organism;
pub mod predictor;
pub mod snn;

pub use affect::{AffectConfig, AffectState, DriveState};
pub use organism::{
    ExperienceRecord, OrganismRuntime, OutcomeAssessment, ReplayConfig, RuntimeConfig,
    RuntimeSnapshot, UtilityWeights,
};
pub use predictor::{CountingPredictor, HeuristicSpec, Predictor};
pub use snn::SpikingBrain;
