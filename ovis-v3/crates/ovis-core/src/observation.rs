use crate::ids::OrganismId;

/// Discrete reward channel used as the first prediction target family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewardChannel {
    Gain,
    Neutral,
    Loss,
}

impl RewardChannel {
    pub const ALL: [RewardChannel; 3] = [
        RewardChannel::Gain,
        RewardChannel::Neutral,
        RewardChannel::Loss,
    ];

    pub fn index(self) -> usize {
        match self {
            RewardChannel::Gain => 0,
            RewardChannel::Neutral => 1,
            RewardChannel::Loss => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RewardChannel::Gain => "Gain",
            RewardChannel::Neutral => "Neutral",
            RewardChannel::Loss => "Loss",
        }
    }
}

/// One sensory channel value as the organism is allowed to see it.
///
/// `value` is a bounded activation in `[0, 1]`; the gateway, not the organism,
/// decides how many channels exist and what they mean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorySignal {
    pub channel: u8,
    pub value: f32,
}

/// Resources the world has already made visible to the organism.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleResources {
    pub energy: f32,
}

/// Everything the organism receives for one tick.
///
/// Invariant: this type is constructed only by the world gateway
/// (`ovis_world::World::observe`).  It never carries hidden state, future
/// random draws or evaluator labels.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub organism_id: OrganismId,
    pub tick: u64,
    pub signals: Vec<SensorySignal>,
    pub visible_resources: VisibleResources,
    pub observation_schema: u32,
}
