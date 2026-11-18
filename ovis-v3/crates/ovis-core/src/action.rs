use crate::ids::{ActionId, OrganismId, PredictionId};
use crate::observation::RewardChannel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionKind {
    /// Attempt the interaction slot `slot` against the current world signal.
    Interact { slot: u8 },
    /// Spend the tick resting; low cost, small visible recovery.
    Rest,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResourceCost {
    pub energy: f32,
}

/// One action the world currently allows, with the cost the organism can see.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionCandidate {
    pub action_id: ActionId,
    pub kind: ActionKind,
    pub estimated_cost: ResourceCost,
    pub legal_under_current_capability: bool,
}

/// Interpretable summary of why an action was chosen.  No black-box score.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionSummary {
    pub utilities: Vec<f64>,
    pub temperature: f64,
    pub policy_revision: u64,
}

/// The organism's answer to one observation.  The world re-validates
/// `selected_action` before anything settles.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionProposal {
    pub organism_id: OrganismId,
    pub tick: u64,
    pub selected_action: ActionId,
    pub prediction_refs: Vec<PredictionId>,
    pub decision_summary: DecisionSummary,
}

/// The world's truthful settlement of one tick, as visible to the organism.
/// Produced only by the world engine after re-validating the proposal.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub organism_id: OrganismId,
    pub tick: u64,
    pub action_id: ActionId,
    pub action_was_legal: bool,
    pub rejection_reason: Option<String>,
    pub reward_channel: RewardChannel,
    /// Energy change actually applied after floor clamping.
    pub resource_delta_visible: f32,
    pub outcome_schema: u32,
}
