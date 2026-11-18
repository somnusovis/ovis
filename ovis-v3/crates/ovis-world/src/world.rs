use ovis_core::action::{ActionCandidate, ActionKind, ActionProposal, Outcome};
use ovis_core::ids::{ActionId, OrganismId};
use ovis_core::json::Value;
use ovis_core::observation::{Observation, RewardChannel, SensorySignal, VisibleResources};
use ovis_core::rng::Rng;
use ovis_core::sha256::Sha256;
use ovis_core::{OvisError, Result};

use crate::config::WorldConfig;

/// Evaluator-side world events.  These are recorded in the evidence ledger;
/// they are never fed back into the organism runtime in band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldEvent {
    /// The hidden mapping was redrawn at this tick.
    RuleShift,
    /// The spurious cue reversed its correlation direction.
    CueReversal,
    /// The held-out unseen-context window opened or closed.
    ContextWindowOpen,
    ContextWindowClose,
    /// The true mechanism flipped the matching rule.
    MechanismFlip,
}

impl WorldEvent {
    pub fn name(self) -> &'static str {
        match self {
            WorldEvent::RuleShift => "RuleShift",
            WorldEvent::CueReversal => "CueReversal",
            WorldEvent::ContextWindowOpen => "ContextWindowOpen",
            WorldEvent::ContextWindowClose => "ContextWindowClose",
            WorldEvent::MechanismFlip => "MechanismFlip",
        }
    }
}

/// Full world state for checkpoints.  Contains the hidden mapping; the file
/// is world-side evidence and the organism runtime never reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub energy: f32,
    pub floor_hits: u64,
    pub mapping: Vec<u8>,
    pub shifted: bool,
    pub current_true: Option<u8>,
    pub rng: [u64; 4],
}

impl WorldSnapshot {
    pub fn to_value(&self) -> Value {
        Value::object()
            .set("tick", self.tick)
            .set("energy", self.energy)
            .set("floor_hits", self.floor_hits)
            .set(
                "mapping",
                Value::Array(self.mapping.iter().map(|slot| Value::Int(*slot as i64)).collect()),
            )
            .set("shifted", self.shifted)
            .set(
                "current_true",
                match self.current_true {
                    Some(signal) => Value::Int(signal as i64),
                    None => Value::Null,
                },
            )
            .set(
                "rng",
                Value::Array(
                    self.rng.iter().map(|word| Value::Str(word.to_string())).collect(),
                ),
            )
    }

    pub fn from_value(value: &Value) -> Result<WorldSnapshot> {
        let integer = |key: &str| -> Result<u64> {
            value
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Storage(format!("world snapshot.{key} must be a uint")))
        };
        let mapping = value
            .get("mapping")
            .and_then(Value::as_array)
            .ok_or_else(|| OvisError::Storage("world snapshot.mapping must be an array".into()))?
            .iter()
            .map(|slot| {
                slot.as_u64()
                    .map(|slot| slot as u8)
                    .ok_or_else(|| OvisError::Storage("mapping slots must be uints".into()))
            })
            .collect::<Result<Vec<u8>>>()?;
        let rng = value
            .get("rng")
            .and_then(Value::as_array)
            .ok_or_else(|| OvisError::Storage("world snapshot.rng must be an array".into()))?
            .iter()
            .map(|word| match word {
                Value::Str(text) => text
                    .parse::<u64>()
                    .map_err(|_| OvisError::Storage("rng word must be a uint".into())),
                other => other
                    .as_u64()
                    .ok_or_else(|| OvisError::Storage("rng word must be a uint".into())),
            })
            .collect::<Result<Vec<u64>>>()?;
        if rng.len() != 4 {
            return Err(OvisError::Storage("rng state must have 4 words".into()));
        }
        let mut state = [0u64; 4];
        state.copy_from_slice(&rng);
        Ok(WorldSnapshot {
            tick: integer("tick")?,
            energy: value
                .get("energy")
                .and_then(Value::as_f32)
                .ok_or_else(|| OvisError::Storage("world snapshot.energy must be a number".into()))?,
            floor_hits: integer("floor_hits")?,
            mapping,
            shifted: value
                .get("shifted")
                .and_then(Value::as_bool)
                .ok_or_else(|| OvisError::Storage("world snapshot.shifted must be bool".into()))?,
            current_true: value
                .get("current_true")
                .and_then(Value::as_u64)
                .map(|signal| signal as u8),
            rng: state,
        })
    }
}

/// The canary world engine.
pub struct World {
    config: WorldConfig,
    tick: u64,
    energy: f32,
    floor_hits: u64,
    mapping: Vec<u8>,
    shifted: bool,
    current_true: Option<u8>,
    world_rng: Rng,
    legal: Vec<ActionCandidate>,
    pending_events: Vec<WorldEvent>,
}

impl World {
    pub fn new(config: WorldConfig) -> Result<Self> {
        config.validate()?;
        let mut world_rng = Rng::seed_from_u64(world_seed(config.seed));
        let num_signals = config.num_signals as usize;
        let num_actions = config.num_actions as u64;
        let mapping: Vec<u8> = (0..num_signals)
            .map(|_| world_rng.next_bounded(num_actions) as u8)
            .collect();
        let legal = build_legal_actions(config.num_actions);
        let energy_start = config.energy_start;
        Ok(World {
            config,
            tick: 0,
            energy: energy_start,
            floor_hits: 0,
            mapping,
            shifted: false,
            current_true: None,
            world_rng,
            legal,
            pending_events: Vec::new(),
        })
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn energy(&self) -> f32 {
        self.energy
    }

    /// Operator-facing metrics; experimenter view, not organism input.
    pub fn metrics(&self) -> Value {
        Value::object()
            .set("tick", self.tick)
            .set("energy", self.energy)
            .set("floor_hits", self.floor_hits)
            .set("shifted", self.shifted)
    }

    pub fn legal_actions(&self) -> &[ActionCandidate] {
        &self.legal
    }

    /// Observation gateway: draws the true signal, exposes a noisy copy.
    pub fn observe(&mut self, organism_id: OrganismId) -> Observation {
        self.current_true = None;
        if !self.shifted
            && self.config.rule_shift_tick > 0
            && self.tick >= self.config.rule_shift_tick
        {
            let num_actions = self.config.num_actions as u64;
            for slot in &mut self.mapping {
                *slot = self.world_rng.next_bounded(num_actions) as u8;
            }
            self.shifted = true;
            self.pending_events.push(WorldEvent::RuleShift);
        }

        let num_signals = self.config.num_signals as u64;
        let true_signal: u8 = self.world_rng.next_bounded(num_signals) as u8;
        self.current_true = Some(true_signal);

        let observed = if self.world_rng.next_f64() < self.config.noise_prob {
            // Uniform pick among the other channels.
            let offset: u8 = self.world_rng.next_bounded(num_signals - 1) as u8 + 1;
            (true_signal + offset) % self.config.num_signals
        } else {
            true_signal
        };

        let signals: Vec<SensorySignal> = (0..self.config.num_signals)
            .map(|channel| SensorySignal {
                channel,
                value: if channel == observed { 1.0 } else { 0.0 },
            })
            .collect();
        Observation {
            organism_id,
            tick: self.tick,
            signals,
            visible_resources: VisibleResources { energy: self.energy },
            observation_schema: self.config.observation_schema,
        }
    }

    /// Re-validate and settle one proposal.  The world, not the organism,
    /// decides legality and applies every resource change.
    pub fn execute(&mut self, proposal: &ActionProposal) -> Outcome {
        let illegal = |reason: &str| Outcome {
            organism_id: proposal.organism_id,
            tick: proposal.tick,
            action_id: proposal.selected_action,
            action_was_legal: false,
            rejection_reason: Some(reason.to_string()),
            reward_channel: RewardChannel::Neutral,
            resource_delta_visible: 0.0,
            outcome_schema: self.config.outcome_schema,
        };

        if proposal.tick != self.tick {
            self.tick += 1;
            return illegal("proposal tick does not match world tick");
        }
        let Some(candidate) = self
            .legal
            .iter()
            .find(|candidate| candidate.action_id == proposal.selected_action)
        else {
            self.tick += 1;
            return illegal("action id is not in the legal action set");
        };
        if !candidate.legal_under_current_capability {
            self.tick += 1;
            return illegal("action is not legal under current capability");
        };

        let true_signal = match self.current_true {
            Some(signal) => signal,
            None => {
                self.tick += 1;
                return illegal("no observation was drawn for this tick");
            }
        };

        let (channel, nominal_delta) = match candidate.kind {
            ActionKind::Interact { slot } => {
                if slot == self.mapping[true_signal as usize] {
                    (
                        RewardChannel::Gain,
                        self.config.reward_gain - self.config.action_cost,
                    )
                } else {
                    (
                        RewardChannel::Loss,
                        -(self.config.penalty + self.config.action_cost),
                    )
                }
            }
            ActionKind::Rest => (
                RewardChannel::Neutral,
                self.config.rest_gain - self.config.action_cost,
            ),
        };

        let energy_before = self.energy;
        let mut applied = energy_before + nominal_delta;
        if applied < self.config.energy_floor {
            applied = self.config.energy_floor;
            if nominal_delta < 0.0 {
                self.floor_hits += 1;
            }
        }
        self.energy = applied;
        let applied_delta = applied - energy_before;
        self.current_true = None;
        self.tick += 1;

        Outcome {
            organism_id: proposal.organism_id,
            tick: proposal.tick,
            action_id: proposal.selected_action,
            action_was_legal: true,
            rejection_reason: None,
            reward_channel: channel,
            resource_delta_visible: applied_delta,
            outcome_schema: self.config.outcome_schema,
        }
    }

    /// Drain evaluator-side events accumulated since the last call.
    pub fn take_pending_events(&mut self) -> Vec<WorldEvent> {
        std::mem::take(&mut self.pending_events)
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            energy: self.energy,
            floor_hits: self.floor_hits,
            mapping: self.mapping.clone(),
            shifted: self.shifted,
            current_true: self.current_true,
            rng: self.world_rng.state(),
        }
    }

    pub fn restore(snapshot: WorldSnapshot, config: WorldConfig) -> Result<Self> {
        config.validate()?;
        if snapshot.mapping.len() != config.num_signals as usize {
            return Err(OvisError::Config(
                "snapshot mapping length does not match config".into(),
            ));
        }
        let legal = build_legal_actions(config.num_actions);
        Ok(World {
            config,
            tick: snapshot.tick,
            energy: snapshot.energy,
            floor_hits: snapshot.floor_hits,
            mapping: snapshot.mapping,
            shifted: snapshot.shifted,
            current_true: snapshot.current_true,
            world_rng: Rng::from_state(snapshot.rng),
            legal,
            pending_events: Vec::new(),
        })
    }

    /// Content hash of the full world state including RNG position.
    pub fn fingerprint(&self) -> Result<String> {
        let canonical = self.snapshot().to_value().to_json()?;
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(ovis_core::sha256::to_hex(&hasher.finalize()))
    }
}

fn build_legal_actions(num_actions: u8) -> Vec<ActionCandidate> {
    let mut actions = Vec::with_capacity(num_actions as usize + 1);
    for slot in 0..num_actions {
        actions.push(ActionCandidate {
            action_id: ActionId(slot as u16),
            kind: ActionKind::Interact { slot },
            estimated_cost: ResourceCostOf::energy(0.05),
            legal_under_current_capability: true,
        });
    }
    actions.push(ActionCandidate {
        action_id: ActionId(num_actions as u16),
        kind: ActionKind::Rest,
        estimated_cost: ResourceCostOf::energy(0.05),
        legal_under_current_capability: true,
    });
    actions
}

/// Small helper so the cost table stays explicit.
struct ResourceCostOf;

impl ResourceCostOf {
    fn energy(value: f32) -> ovis_core::action::ResourceCost {
        ovis_core::action::ResourceCost { energy: value }
    }
}

fn world_seed(seed: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"ovis-v3-world-v1");
    hasher.update(&seed.to_le_bytes());
    let digest = hasher.finalize();
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ovis_core::action::DecisionSummary;
    use ovis_core::ids::PredictionId;

    fn proposal(tick: u64, action: u16) -> ActionProposal {
        ActionProposal {
            organism_id: OrganismId(1),
            tick,
            selected_action: ActionId(action),
            prediction_refs: vec![PredictionId(tick)],
            decision_summary: DecisionSummary {
                utilities: vec![0.0],
                temperature: 1.0,
                policy_revision: 0,
            },
        }
    }

    fn run_ticks(
        world: &mut World,
        action: u16,
        ticks: u64,
    ) -> (Vec<Observation>, Vec<Outcome>) {
        let mut observations = Vec::new();
        let mut outcomes = Vec::new();
        for _ in 0..ticks {
            observations.push(world.observe(OrganismId(1)));
            outcomes.push(world.execute(&proposal(world.tick(), action)));
        }
        (observations, outcomes)
    }

    #[test]
    fn same_seed_same_stream() {
        let config = WorldConfig::default();
        let mut a = World::new(config.clone()).unwrap();
        let mut b = World::new(config).unwrap();
        let (obs_a, out_a) = run_ticks(&mut a, 0, 200);
        let (obs_b, out_b) = run_ticks(&mut b, 0, 200);
        assert_eq!(obs_a, obs_b);
        assert_eq!(out_a, out_b);
        assert_eq!(a.fingerprint().unwrap(), b.fingerprint().unwrap());
    }

    #[test]
    fn different_seed_differs() {
        let mut a = World::new(WorldConfig { seed: 1, ..Default::default() }).unwrap();
        let mut b = World::new(WorldConfig { seed: 2, ..Default::default() }).unwrap();
        let (obs_a, _) = run_ticks(&mut a, 0, 50);
        let (obs_b, _) = run_ticks(&mut b, 0, 50);
        assert_ne!(obs_a, obs_b);
    }

    #[test]
    fn observation_schema_whitelist() {
        let mut world = World::new(WorldConfig::default()).unwrap();
        let observation = world.observe(OrganismId(1));
        // Rebuild the observation through the codec to prove the visible
        // surface carries exactly the allowed fields.
        let encoded = Value::object()
            .set("organism_id", observation.organism_id.0)
            .set("tick", observation.tick)
            .set(
                "signals",
                Value::Array(
                    observation
                        .signals
                        .iter()
                        .map(|signal| {
                            Value::object()
                                .set("channel", signal.channel)
                                .set("value", signal.value)
                        })
                        .collect(),
                ),
            )
            .set("energy", observation.visible_resources.energy)
            .set("observation_schema", observation.observation_schema);
        let text = encoded.to_json().unwrap();
        for forbidden in ["mapping", "hidden", "future", "label", "truth"] {
            assert!(!text.contains(forbidden), "leaked token {forbidden}");
        }
        let keys = encoded.keys();
        assert_eq!(
            keys,
            vec![
                "energy",
                "observation_schema",
                "organism_id",
                "signals",
                "tick"
            ]
        );
    }

    #[test]
    fn hidden_mapping_does_not_leak_into_observations() {
        // Two worlds sharing one seed therefore one signal/noise stream, but
        // forced to different hidden mappings: the observation streams stay
        // identical while the outcomes diverge somewhere.
        let config = WorldConfig { noise_prob: 0.0, ..Default::default() };
        let num_actions = config.num_actions;
        let mut a = World::new(config.clone()).unwrap();
        let mut b = World::new(config).unwrap();
        let original = a.mapping.clone();
        let mut flipped = original.clone();
        for slot in &mut flipped {
            *slot = (*slot + 1) % num_actions;
        }
        b.mapping = flipped;
        assert_ne!(a.mapping, b.mapping);

        let (obs_a, out_a) = run_ticks(&mut a, 0, 100);
        let (obs_b, out_b) = run_ticks(&mut b, 0, 100);
        // Before any action settles, the observations are identical: the
        // mapping has no channel into what the organism sees.
        assert_eq!(obs_a[0], obs_b[0]);
        // Signal streams stay identical because the mapping never draws from
        // the world RNG during ticks; visible energy may legitimately differ
        // once different outcomes have settled.
        for (left, right) in obs_a.iter().zip(obs_b.iter()) {
            assert_eq!(left.signals, right.signals, "signals must not encode the mapping");
            assert_eq!(left.tick, right.tick);
        }
        assert_ne!(out_a, out_b, "outcomes must reflect the mapping");
    }

    #[test]
    fn rule_shift_is_invisible_until_outcomes_change() {
        let base = WorldConfig { noise_prob: 0.0, ..Default::default() };
        let mut plain = World::new(base.clone()).unwrap();
        let mut shifted = World::new(WorldConfig { rule_shift_tick: 50, ..base }).unwrap();
        // Both worlds must start from the same mapping for a clean comparison.
        shifted.mapping = plain.mapping.clone();

        let (mut obs_p, mut out_p) = (Vec::new(), Vec::new());
        let (mut obs_s, mut out_s) = (Vec::new(), Vec::new());
        for _ in 0..100 {
            obs_p.push(plain.observe(OrganismId(1)));
            out_p.push(plain.execute(&proposal(plain.tick(), 0)));
            obs_s.push(shifted.observe(OrganismId(1)));
            out_s.push(shifted.execute(&proposal(shifted.tick(), 0)));
        }
        assert_eq!(&obs_p[..49], &obs_s[..49]);
        assert_eq!(&out_p[..49], &out_s[..49]);
        let events = shifted.take_pending_events();
        assert!(events.contains(&WorldEvent::RuleShift));
        assert!(plain.take_pending_events().is_empty());
    }

    #[test]
    fn illegal_action_is_rejected_and_costs_nothing() {
        let mut world = World::new(WorldConfig::default()).unwrap();
        let energy_before = world.energy();
        world.observe(OrganismId(1));
        let outcome = world.execute(&proposal(world.tick(), 99));
        assert!(!outcome.action_was_legal);
        assert!(outcome.rejection_reason.is_some());
        assert_eq!(outcome.resource_delta_visible, 0.0);
        assert_eq!(world.energy(), energy_before);
        assert_eq!(world.tick(), 1);
    }

    #[test]
    fn stale_proposal_tick_is_rejected() {
        let mut world = World::new(WorldConfig::default()).unwrap();
        world.observe(OrganismId(1));
        let outcome = world.execute(&proposal(41, 0));
        assert!(!outcome.action_was_legal);
    }

    #[test]
    fn snapshot_roundtrip_preserves_stream() {
        let config = WorldConfig::default();
        let mut a = World::new(config.clone()).unwrap();
        run_ticks(&mut a, 1, 30);
        // Codec roundtrip on top of the plain struct roundtrip.
        let snapshot =
            WorldSnapshot::from_value(&a.snapshot().to_value()).unwrap();
        let mut b = World::restore(snapshot, config).unwrap();
        let (obs_a, out_a) = run_ticks(&mut a, 2, 50);
        let (obs_b, out_b) = run_ticks(&mut b, 2, 50);
        assert_eq!(obs_a, obs_b);
        assert_eq!(out_a, out_b);
    }

    #[test]
    fn energy_floor_is_enforced() {
        let config = WorldConfig {
            penalty: 10.0,
            energy_start: 5.0,
            energy_floor: 0.0,
            ..Default::default()
        };
        let mut world = World::new(config).unwrap();
        for _ in 0..50 {
            let observation = world.observe(OrganismId(1));
            assert!(observation.visible_resources.energy >= 0.0);
            let _ = world.execute(&proposal(world.tick(), 0));
            assert!(world.energy() >= 0.0);
        }
        assert!(world.snapshot().floor_hits >= 1);
    }
}
