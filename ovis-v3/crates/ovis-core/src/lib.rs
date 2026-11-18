//! OVIS v3 core: vocabulary types plus the std-only foundations.
//!
//! The build hosts are offline, so this workspace carries no crates.io
//! dependencies.  The JSON codec, SHA-256 and the recoverable RNG live here
//! and are shared by every other crate.
//!
//! `Observation` and `Outcome` can be produced only through the world
//! gateway; that boundary is enforced by module privacy, not convention.
pub mod action;
pub mod budget;
pub mod error;
pub mod ids;
pub mod json;
pub mod observation;
pub mod prediction;
pub mod rng;
pub mod sha256;

pub use error::OvisError;

pub type Result<T> = std::result::Result<T, OvisError>;
