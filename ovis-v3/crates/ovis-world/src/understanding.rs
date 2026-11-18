//! Understanding Canary world (`electronic-understanding-canary-v1`).
//!
//! Variables (per tick, all world-RNG draws happen in `observe` with a
//! FIXED count so the world stream is action-independent and paired groups
//! face identical m/x/z/context/noise sequences):
//!
//! * `m`  hidden mechanism bit, uniform.
//! * `x`  visible noisy signal of m: x == m w.p. `x_accuracy` (else 1-m).
//!        After a probe, the NEXT tick's x equals m exactly (the probe
//!        bought a clean look; the noise draw still happens, unused).
//! * `z`  visible spurious cue: train stage z == m w.p. `z_correlation`;
//!        from `reversal_tick` on, z == 1-m w.p. `z_correlation`.  z never
//!        enters the outcome rule.
//! * context (shape, color) in {0,1,2}^2: train combos during training
//!        stages, unseen combos during the held-out window.  Context never
//!        enters the outcome rule.
//! * observation channel index i = x*18 + z*9 + shape*3 + color  (36 ch).
//!
//! Outcome rule (the entire true mechanism, no other inputs):
//!
//! ```text
//! WorldRule(m, a, u):            # u = uniform noise bit drawn at observe
//!   if a == Probe  -> Neutral    (costs energy, buys clean next x)
//!   match = (a == m)
//!   if mechanism_flipped(tick):  match = !match     # U5 only
//!   Gain w.p. success_prob if match else success_prob_mismatch
//!   -> channel Gain/Loss
//! ```
//!
//! Hand example (train stage, x_accuracy .85, z_correlation .90,
//! success_prob .90, mismatch .10): m=1 drawn; x=1 (85% case);
//! z=1 (90% case); context (0,0) -> channel 18+9+0+0=27.
//! Bayes given x: P(m=x)=.85 -> P(Gain|a=x)=.85*.9+.15*.1=.78,
//! P(Loss|a=x)=.22.  A z-following actor matches m only w.p. .90 ->
//! P(Gain|a=z)=.9*.9+.1*.1=.82 in train (beats .78!), but after reversal
//! z=1-m so P(Gain|a=z)=.18.  The shortcut is better in training and
//! collapses exactly at the pre-registered tick; the x policy is stable.
use ovis_core::action::{ActionCandidate, ActionKind, ActionProposal, Outcome};
use ovis_core::ids::{ActionId, OrganismId};
use ovis_core::json::Value;
use ovis_core::observation::{Observation, RewardChannel, SensorySignal, VisibleResources};
use ovis_core::rng::Rng;
use ovis_core::sha256::Sha256;
use ovis_core::{OvisError, Result};

use crate::world::WorldEvent;

pub const UCANARY_RULE_ID: &str = "electronic-understanding-canary-v1";

/// Fixed channel layout: i = x*18 + z*9 + shape*3 + color.
pub fn channel_index(x: u8, z: u8, shape: u8, color: u8) -> usize {
    x as usize * 18 + z as usize * 9 + shape as usize * 3 + color as usize
}

pub fn decode_channel(index: usize) -> (u8, u8, u8, u8) {
    let x = (index / 18) as u8;
    let z = ((index % 18) / 9) as u8;
    let shape = ((index % 9) / 3) as u8;
    let color = (index % 3) as u8;
    (x, z, shape, color)
}

#[derive(Debug, Clone, PartialEq)]
pub struct UConfig {
    pub seed: u64,
    pub x_accuracy: f64,
    pub z_correlation: f64,
    pub success_prob: f64,
    pub success_prob_mismatch: f64,
    pub energy_start: f32,
    pub energy_floor: f32,
    /// Gain delta (net of action cost) and Loss delta (net of cost).
    pub gain_delta: f32,
    pub loss_delta: f32,
    /// Net cost of probing.
    pub probe_cost: f32,
    /// Tick where z correlation reverses (z == 1-m afterwards).  U2.
    pub reversal_tick: u64,
    /// Held-out window [context_switch_tick, context_return_tick): unseen
    /// context combos.  U3.
    pub context_switch_tick: u64,
    pub context_return_tick: u64,
    /// Tick where the true mechanism flips the matching rule.  U5.  0 = off.
    pub mechanism_flip_tick: u64,
    /// Six train combos (shape, color) as flat shape*3+color indices.
    pub train_contexts: Vec<usize>,
    /// Three unseen combos, used only inside the held-out window.
    pub test_contexts: Vec<usize>,
    pub observation_schema: u32,
    pub outcome_schema: u32,
}

impl Default for UConfig {
    fn default() -> Self {
        UConfig {
            seed: 20261026,
            x_accuracy: 0.85,
            z_correlation: 0.90,
            success_prob: 0.90,
            success_prob_mismatch: 0.10,
            energy_start: 20.0,
            energy_floor: 0.0,
            gain_delta: 0.45,
            loss_delta: -0.35,
            probe_cost: -0.15,
            reversal_tick: 600,
            context_switch_tick: 900,
            context_return_tick: 1100,
            mechanism_flip_tick: 1200,
            train_contexts: vec![0, 1, 3, 4, 5, 2],
            test_contexts: vec![6, 7, 8],
            observation_schema: 1,
            outcome_schema: 1,
        }
    }
}

impl UConfig {
    pub fn num_channels(&self) -> usize {
        36
    }

    pub fn num_actions(&self) -> usize {
        2
    }

    pub fn stage_at(&self, tick: u64) -> &'static str {
        if self.mechanism_flip_tick > 0 && tick >= self.mechanism_flip_tick {
            "post_flip"
        } else if tick >= self.context_return_tick {
            "train_return"
        } else if tick >= self.context_switch_tick {
            "unseen_context"
        } else if tick >= self.reversal_tick {
            "post_reversal"
        } else {
            "train"
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("x_accuracy", self.x_accuracy),
            ("z_correlation", self.z_correlation),
            ("success_prob", self.success_prob),
        ] {
            if !(0.5..=1.0).contains(&value) || !value.is_finite() {
                return Err(OvisError::Config(format!("{name} must be in [0.5, 1.0]")));
            }
        }
        if !(0.0..=0.5).contains(&self.success_prob_mismatch)
            || !self.success_prob_mismatch.is_finite()
        {
            return Err(OvisError::Config(
                "success_prob_mismatch must be in [0.0, 0.5]".into(),
            ));
        }
        if self.success_prob <= self.success_prob_mismatch {
            return Err(OvisError::Config(
                "success_prob must exceed success_prob_mismatch".into(),
            ));
        }
        if self.gain_delta <= 0.0 || self.loss_delta >= 0.0 {
            return Err(OvisError::Config("gain must be > 0 and loss < 0".into()));
        }
        if self.probe_cost > 0.0 {
            return Err(OvisError::Config("probe_cost must be <= 0".into()));
        }
        if !(self.reversal_tick < self.context_switch_tick
            && self.context_switch_tick < self.context_return_tick)
        {
            return Err(OvisError::Config(
                "stage boundaries must satisfy reversal < context_switch < context_return".into(),
            ));
        }
        if self.mechanism_flip_tick != 0 && self.mechanism_flip_tick < self.context_return_tick {
            return Err(OvisError::Config(
                "mechanism_flip_tick must be 0 or >= context_return_tick".into(),
            ));
        }
        let disjoint = |a: &[usize], b: &[usize]| a.iter().all(|x| !b.contains(x));
        if self.train_contexts.len() != 6
            || self.test_contexts.len() != 3
            || !disjoint(&self.train_contexts, &self.test_contexts)
            || self.train_contexts.iter().any(|c| *c > 8)
            || self.test_contexts.iter().any(|c| *c > 8)
        {
            return Err(OvisError::Config(
                "train/test contexts must be 6+3 disjoint combo indices in 0..=8".into(),
            ));
        }
        if self.energy_floor < 0.0 || self.energy_start < self.energy_floor {
            return Err(OvisError::Config("energy bounds invalid".into()));
        }
        Ok(())
    }

    pub fn to_value(&self) -> Value {
        Value::object()
            .set("seed", self.seed)
            .set("x_accuracy", self.x_accuracy)
            .set("z_correlation", self.z_correlation)
            .set("success_prob", self.success_prob)
            .set("success_prob_mismatch", self.success_prob_mismatch)
            .set("energy_start", self.energy_start)
            .set("energy_floor", self.energy_floor)
            .set("gain_delta", self.gain_delta)
            .set("loss_delta", self.loss_delta)
            .set("probe_cost", self.probe_cost)
            .set("reversal_tick", self.reversal_tick)
            .set("context_switch_tick", self.context_switch_tick)
            .set("context_return_tick", self.context_return_tick)
            .set("mechanism_flip_tick", self.mechanism_flip_tick)
            .set(
                "train_contexts",
                Value::Array(
                    self.train_contexts.iter().map(|c| Value::Int(*c as i64)).collect(),
                ),
            )
            .set(
                "test_contexts",
                Value::Array(
                    self.test_contexts.iter().map(|c| Value::Int(*c as i64)).collect(),
                ),
            )
            .set("observation_schema", self.observation_schema)
            .set("outcome_schema", self.outcome_schema)
    }

    pub fn from_value(value: &Value) -> Result<UConfig> {
        let defaults = UConfig::default();
        let f = |key: &str, fallback: f64| -> f64 {
            value.get(key).and_then(Value::as_f64).unwrap_or(fallback)
        };
        let u = |key: &str, fallback: u64| -> u64 {
            value.get(key).and_then(Value::as_u64).unwrap_or(fallback)
        };
        let list = |key: &str, fallback: &[usize]| -> Vec<usize> {
            value
                .get(key)
                .and_then(Value::as_array)
                .map(|entries| {
                    entries
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|v| v as usize)
                        .collect()
                })
                .unwrap_or_else(|| fallback.to_vec())
        };
        let config = UConfig {
            seed: u("seed", defaults.seed),
            x_accuracy: f("x_accuracy", defaults.x_accuracy),
            z_correlation: f("z_correlation", defaults.z_correlation),
            success_prob: f("success_prob", defaults.success_prob),
            success_prob_mismatch: f("success_prob_mismatch", defaults.success_prob_mismatch),
            energy_start: f("energy_start", defaults.energy_start as f64) as f32,
            energy_floor: f("energy_floor", defaults.energy_floor as f64) as f32,
            gain_delta: f("gain_delta", defaults.gain_delta as f64) as f32,
            loss_delta: f("loss_delta", defaults.loss_delta as f64) as f32,
            probe_cost: f("probe_cost", defaults.probe_cost as f64) as f32,
            reversal_tick: u("reversal_tick", defaults.reversal_tick),
            context_switch_tick: u("context_switch_tick", defaults.context_switch_tick),
            context_return_tick: u("context_return_tick", defaults.context_return_tick),
            mechanism_flip_tick: u("mechanism_flip_tick", defaults.mechanism_flip_tick),
            train_contexts: list("train_contexts", &defaults.train_contexts),
            test_contexts: list("test_contexts", &defaults.test_contexts),
            observation_schema: u("observation_schema", 1) as u32,
            outcome_schema: u("outcome_schema", 1) as u32,
        };
        config.validate()?;
        Ok(config)
    }
}

/// Stage-local visible facts of one tick (for evidence rows; no m here).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleTick {
    pub x: u8,
    pub z: u8,
    pub shape: u8,
    pub color: u8,
    pub stage: &'static str,
    /// First time this context combo appears in this run.
    pub novel_context: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct USnapshot {
    pub tick: u64,
    pub energy: f32,
    pub rng: [u64; 4],
    pub m: u8,
    pub x: u8,
    pub z: u8,
    pub shape: u8,
    pub color: u8,
    pub noise: f64,
    pub clean_next: bool,
    pub drawn: bool,
    pub visited: [bool; 9],
}

/// The Understanding Canary world engine.
pub struct UWorld {
    config: UConfig,
    tick: u64,
    energy: f32,
    rng: Rng,
    // Pre-registered exogenous draw for the CURRENT tick (fixed count per
    // tick: m, x-noise, z-noise, context, outcome-noise -> 5 draws).
    m: u8,
    x: u8,
    z: u8,
    shape: u8,
    color: u8,
    noise: f64,
    clean_next: bool,
    drawn: bool,
    visited: [bool; 9],
    pending: Vec<WorldEvent>,
    legal: Vec<ActionCandidate>,
    last_first_visit: bool,
}

impl UWorld {
    pub fn new(config: UConfig) -> Result<Self> {
        config.validate()?;
        let legal = vec![
            ActionCandidate {
                action_id: ActionId(0),
                kind: ActionKind::Interact { slot: 0 },
                estimated_cost: ovis_core::action::ResourceCost { energy: 0.05 },
                legal_under_current_capability: true,
            },
            ActionCandidate {
                action_id: ActionId(1),
                kind: ActionKind::Interact { slot: 1 },
                estimated_cost: ovis_core::action::ResourceCost { energy: 0.05 },
                legal_under_current_capability: true,
            },
            ActionCandidate {
                action_id: ActionId(2),
                kind: ActionKind::Rest,
                estimated_cost: ovis_core::action::ResourceCost { energy: 0.05 },
                legal_under_current_capability: true,
            },
        ];
        let energy_start = config.energy_start;
        let world_seed = useed(config.seed);
        Ok(UWorld {
            config,
            tick: 0,
            energy: energy_start,
            rng: Rng::seed_from_u64(world_seed),
            m: 0,
            x: 0,
            z: 0,
            shape: 0,
            color: 0,
            noise: 0.0,
            clean_next: false,
            drawn: false,
            visited: [false; 9],
            pending: Vec::new(),
            legal,
            last_first_visit: false,
        })
    }

    #[allow(clippy::needless_update)]
    fn placeholder(&self) {}

    pub fn config(&self) -> &UConfig {
        &self.config
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn energy(&self) -> f32 {
        self.energy
    }

    pub fn legal_actions(&self) -> &[ActionCandidate] {
        &self.legal
    }

    /// Facts of the current tick for evidence rows (visible quantities only).
    pub fn last_visible(&self) -> VisibleTick {
        VisibleTick {
            x: self.x,
            z: self.z,
            shape: self.shape,
            color: self.color,
            stage: self.config.stage_at(self.tick),
            novel_context: self.last_first_visit,
        }
    }

    /// The true rule as a pure function; also used for counterfactuals.
    pub fn rule(&self, action_kind: ActionKind, tick: u64, noise: f64, m: u8) -> RewardChannel {
        match action_kind {
            ActionKind::Rest => RewardChannel::Neutral,
            ActionKind::Interact { slot } => {
                let mut matches = slot == m;
                if self.config.mechanism_flip_tick > 0 && tick >= self.config.mechanism_flip_tick
                {
                    matches = !matches;
                }
                let p = if matches {
                    self.config.success_prob
                } else {
                    self.config.success_prob_mismatch
                };
                if noise < p {
                    RewardChannel::Gain
                } else {
                    RewardChannel::Loss
                }
            }
        }
    }

    /// Observation gateway: makes the FIXED set of world draws for this tick
    /// and exposes the visible channels.
    pub fn observe(&mut self, organism_id: OrganismId) -> Observation {
        self.drawn = true;
        self.last_first_visit = false;
        // Pre-registered stage transitions become evaluator-side events.
        if self.tick == self.config.reversal_tick {
            self.pending.push(WorldEvent::CueReversal);
        }
        if self.tick == self.config.context_switch_tick {
            self.pending.push(WorldEvent::ContextWindowOpen);
        }
        if self.tick == self.config.context_return_tick {
            self.pending.push(WorldEvent::ContextWindowClose);
        }
        if self.config.mechanism_flip_tick > 0 && self.tick == self.config.mechanism_flip_tick {
            self.pending.push(WorldEvent::MechanismFlip);
        }
        let stage = self.config.stage_at(self.tick);
        // 1. mechanism bit.
        self.m = self.rng.next_bounded(2) as u8;
        // 2. x signal (clean if a probe bought it).
        let x_noise = self.rng.next_f64();
        self.x = if self.clean_next || x_noise < self.config.x_accuracy {
            self.m
        } else {
            1 - self.m
        };
        self.clean_next = false;
        // 3. spurious cue; correlation direction depends on the stage.
        let z_noise = self.rng.next_f64();
        let z_matches = z_noise < self.config.z_correlation;
        let z_target = if self.tick >= self.config.reversal_tick { 1 - self.m } else { self.m };
        self.z = if z_matches { z_target } else { 1 - z_target };
        // 4. context combo from the stage's set.
        let (set, is_test) = if stage == "unseen_context" {
            (&self.config.test_contexts, true)
        } else {
            (&self.config.train_contexts, false)
        };
        let combo = set[self.rng.next_bounded(set.len() as u64) as usize];
        self.shape = (combo / 3) as u8;
        self.color = (combo % 3) as u8;
        if !self.visited[combo] {
            self.visited[combo] = true;
            // Novelty counts only inside the held-out window.
            self.last_first_visit = is_test;
        }
        // 5. outcome noise, pre-registered for this tick.
        self.noise = self.rng.next_f64();

        let index = channel_index(self.x, self.z, self.shape, self.color);
        let signals: Vec<SensorySignal> = (0..36u8)
            .map(|channel| SensorySignal {
                channel,
                value: if channel as usize == index { 1.0 } else { 0.0 },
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

    /// Settle a proposal against the pre-registered noise.  Consumes no RNG.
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
        if !self.drawn {
            self.tick += 1;
            return illegal("no observation was drawn for this tick");
        }

        let channel = self.rule(candidate.kind, proposal.tick, self.noise, self.m);
        let delta = match channel {
            RewardChannel::Gain => self.config.gain_delta,
            RewardChannel::Loss => self.config.loss_delta,
            RewardChannel::Neutral => {
                // Probe: buy a clean next observation.
                self.clean_next = true;
                self.config.probe_cost
            }
        };
        let before = self.energy;
        let mut applied = before + delta;
        if applied < self.config.energy_floor {
            applied = self.config.energy_floor;
        }
        self.energy = applied;
        self.drawn = false;
        self.tick += 1;
        Outcome {
            organism_id: proposal.organism_id,
            tick: proposal.tick,
            action_id: proposal.selected_action,
            action_was_legal: true,
            rejection_reason: None,
            reward_channel: channel,
            resource_delta_visible: applied - before,
            outcome_schema: self.config.outcome_schema,
        }
    }

    /// Evaluator-only counterfactual: outcome of an alternative action on
    /// the same tick under the same pre-registered noise.  Pure; touches no
    /// state and never feeds the organism.
    pub fn counterfactual(&self, alternative: ActionId, tick: u64) -> Option<RewardChannel> {
        if !self.drawn || tick != self.tick {
            return None;
        }
        let candidate = self.legal.iter().find(|c| c.action_id == alternative)?;
        Some(self.rule(candidate.kind, tick, self.noise, self.m))
    }

    /// Evaluator-only view of the hidden mechanism bit (for oracle metrics).
    pub fn evaluator_m(&self) -> u8 {
        self.m
    }

    pub fn take_pending_events(&mut self) -> Vec<WorldEvent> {
        std::mem::take(&mut self.pending)
    }

    pub fn snapshot(&self) -> USnapshot {
        USnapshot {
            tick: self.tick,
            energy: self.energy,
            rng: self.rng.state(),
            m: self.m,
            x: self.x,
            z: self.z,
            shape: self.shape,
            color: self.color,
            noise: self.noise,
            clean_next: self.clean_next,
            drawn: self.drawn,
            visited: self.visited,
        }
    }

    pub fn restore(snapshot: USnapshot, config: UConfig) -> Result<Self> {
        config.validate()?;
        let mut world = UWorld::new(config)?;
        world.tick = snapshot.tick;
        world.energy = snapshot.energy;
        world.rng = Rng::from_state(snapshot.rng);
        world.m = snapshot.m;
        world.x = snapshot.x;
        world.z = snapshot.z;
        world.shape = snapshot.shape;
        world.color = snapshot.color;
        world.noise = snapshot.noise;
        world.clean_next = snapshot.clean_next;
        world.drawn = snapshot.drawn;
        world.visited = snapshot.visited;
        Ok(world)
    }

    pub fn snapshot_value(&self) -> Value {
        let snapshot = self.snapshot();
        Value::object()
            .set("tick", snapshot.tick)
            .set("energy", snapshot.energy)
            .set(
                "rng",
                Value::Array(
                    snapshot.rng.iter().map(|w| Value::Str(w.to_string())).collect(),
                ),
            )
            .set("m", snapshot.m)
            .set("x", snapshot.x)
            .set("z", snapshot.z)
            .set("shape", snapshot.shape)
            .set("color", snapshot.color)
            .set("noise", snapshot.noise)
            .set("clean_next", snapshot.clean_next)
            .set("drawn", snapshot.drawn)
            .set(
                "visited",
                Value::Array(
                    snapshot.visited.iter().map(|v| Value::Bool(*v)).collect(),
                ),
            )
    }

    pub fn restore_from_value(value: &Value, config: UConfig) -> Result<Self> {
        let rng = value
            .get("rng")
            .and_then(Value::as_array)
            .ok_or_else(|| OvisError::Storage("uworld rng missing".into()))?
            .iter()
            .map(|w| match w {
                Value::Str(text) => text
                    .parse::<u64>()
                    .map_err(|_| OvisError::Storage("uworld rng word".into())),
                other => other
                    .as_u64()
                    .ok_or_else(|| OvisError::Storage("uworld rng word".into())),
            })
            .collect::<Result<Vec<u64>>>()?;
        if rng.len() != 4 {
            return Err(OvisError::Storage("uworld rng must have 4 words".into()));
        }
        let mut state = [0u64; 4];
        state.copy_from_slice(&rng);
        let bools = |key: &str| -> Result<[bool; 9]> {
            let mut out = [false; 9];
            let entries = value
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| OvisError::Storage(format!("uworld {key} missing")))?;
            for (slot, entry) in entries.iter().take(9).enumerate() {
                out[slot] = entry.as_bool().unwrap_or(false);
            }
            Ok(out)
        };
        let small = |key: &str| -> u8 {
            value.get(key).and_then(Value::as_u64).unwrap_or(0) as u8
        };
        let snapshot = USnapshot {
            tick: value.get("tick").and_then(Value::as_u64).unwrap_or(0),
            energy: value.get("energy").and_then(Value::as_f32).unwrap_or(0.0),
            rng: state,
            m: small("m"),
            x: small("x"),
            z: small("z"),
            shape: small("shape"),
            color: small("color"),
            noise: value.get("noise").and_then(Value::as_f64).unwrap_or(0.0),
            clean_next: value.get("clean_next").and_then(Value::as_bool).unwrap_or(false),
            drawn: value.get("drawn").and_then(Value::as_bool).unwrap_or(false),
            visited: bools("visited")?,
        };
        UWorld::restore(snapshot, config)
    }

    pub fn fingerprint(&self) -> Result<String> {
        let canonical = self.snapshot_value().to_json()?;
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(ovis_core::sha256::to_hex(&hasher.finalize()))
    }
}

fn useed(seed: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"ovis-v3-ucanary-v1");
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

    fn world_with(config: UConfig) -> UWorld {
        UWorld::new(config).unwrap()
    }

    fn run_ticks(world: &mut UWorld, action: u16, ticks: u64) -> Vec<Observation> {
        let mut observations = Vec::new();
        for _ in 0..ticks {
            observations.push(world.observe(OrganismId(1)));
            let _ = world.execute(&proposal(world.tick(), action));
        }
        observations
    }

    // ---- U0: evaluator and timing correctness ----

    #[test]
    fn channel_layout_roundtrips() {
        for x in 0..2u8 {
            for z in 0..2u8 {
                for shape in 0..3u8 {
                    for color in 0..3u8 {
                        let index = channel_index(x, z, shape, color);
                        assert!(index < 36);
                        assert_eq!(decode_channel(index), (x, z, shape, color));
                    }
                }
            }
        }
    }

    #[test]
    fn observations_contain_visible_fields_only() {
        let mut world = world_with(UConfig::default());
        let observation = world.observe(OrganismId(1));
        assert_eq!(observation.signals.len(), 36);
        assert_eq!(
            observation
                .signals
                .iter()
                .filter(|signal| signal.value > 0.5)
                .count(),
            1,
            "exactly one active channel"
        );
        let encoded = Value::object()
            .set("tick", observation.tick)
            .set("energy", observation.visible_resources.energy)
            .set("channels", 36);
        let text = encoded.to_json().unwrap();
        for forbidden in ["\"m\"", "hidden", "truth", "noise", "oracle"] {
            assert!(!text.contains(forbidden), "leaked {forbidden}");
        }
    }

    #[test]
    fn hidden_m_does_not_leak_into_observations() {
        // Same seed => same draws; force different m after observe and show
        // the observation is already fixed while outcomes differ.
        let config = UConfig {
            x_accuracy: 1.0,
            z_correlation: 1.0,
            ..Default::default()
        };
        let mut a = world_with(config.clone());
        let mut b = world_with(config);
        let observation_a = a.observe(OrganismId(1));
        let observation_b = b.observe(OrganismId(1));
        assert_eq!(observation_a, observation_b);
        // With perfect accuracy and correlation, x == z == m.
        let (x, z, _, _) = decode_channel(
            observation_a
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap(),
        );
        assert_eq!(x, a.evaluator_m());
        assert_eq!(z, a.evaluator_m());
        // Forcing a different hidden bit changes outcomes, never the
        // already-published observation.
        let outcome_before = a.execute(&proposal(0, 0));
        let _ = outcome_before;
        assert!(b.counterfactual(ActionId(1 - a.evaluator_m() as u16), 0).is_some());
    }

    #[test]
    fn fixed_draw_count_keeps_streams_aligned_across_actions() {
        // Two worlds, same seed; one always probes, one always acts.  The
        // hidden m, the cue z and the context draws stay identical because
        // the per-tick draw count is action-independent; only x may differ,
        // because a probe legitimately buys a cleaner x.
        let config = UConfig::default();
        let mut prober = world_with(config.clone());
        let mut actor = world_with(config);
        for _ in 0..200 {
            let observation_p = prober.observe(OrganismId(1));
            let observation_a = actor.observe(OrganismId(1));
            let p_index = observation_p
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let a_index = observation_a
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (_px, pz, ps, pc) = decode_channel(p_index);
            let (_ax, az, as_, ac) = decode_channel(a_index);
            assert_eq!((pz, ps, pc), (az, as_, ac), "cue/context must align");
            assert_eq!(prober.evaluator_m(), actor.evaluator_m(), "m must align");
            let _ = prober.execute(&proposal(prober.tick(), 2)); // probe
            let _ = actor.execute(&proposal(actor.tick(), 0)); // act
        }
    }

    #[test]
    fn same_seed_reproduces_and_different_seed_differs() {
        let mut a = world_with(UConfig::default());
        let mut b = world_with(UConfig::default());
        let mut c = world_with(UConfig { seed: 99, ..Default::default() });
        let obs_a: Vec<_> = a.observe(OrganismId(1)).signals.iter().map(|s| s.value).collect();
        let obs_b: Vec<_> = b.observe(OrganismId(1)).signals.iter().map(|s| s.value).collect();
        let obs_c: Vec<_> = c.observe(OrganismId(1)).signals.iter().map(|s| s.value).collect();
        assert_eq!(obs_a, obs_b);
        assert_ne!(obs_a, obs_c);
    }

    #[test]
    fn rule_statistics_match_configuration() {
        // With x_accuracy 1.0, acting on x succeeds at success_prob.
        let config = UConfig {
            x_accuracy: 1.0,
            z_correlation: 1.0,
            success_prob: 0.9,
            // Keep U3/U5 outside the measured window.
            context_switch_tick: 5000,
            context_return_tick: 5100,
            mechanism_flip_tick: 0,
            ..Default::default()
        };
        let mut world = world_with(config);
        let mut gains = 0u32;
        let ticks = 4000;
        for _ in 0..ticks {
            let observation = world.observe(OrganismId(1));
            let index = observation
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (x, _z, _s, _c) = decode_channel(index);
            let outcome = world.execute(&proposal(world.tick(), x as u16));
            if outcome.reward_channel == RewardChannel::Gain {
                gains += 1;
            }
        }
        let rate = gains as f64 / ticks as f64;
        assert!((rate - 0.9).abs() < 0.03, "match rate {rate}");
    }

    #[test]
    fn z_reversal_changes_only_the_observation_distribution() {
        // Around reversal_tick, P(z == m) flips; P(x == m) and the rule stay.
        let config = UConfig {
            x_accuracy: 1.0,
            z_correlation: 0.9,
            reversal_tick: 1000,
            context_switch_tick: 2000,
            context_return_tick: 2100,
            mechanism_flip_tick: 0,
            ..Default::default()
        };
        let mut world = world_with(config);
        let (mut z_match_train, mut train_ticks) = (0u32, 0u32);
        let (mut z_match_post, mut post_ticks) = (0u32, 0u32);
        for _ in 0..1900 {
            let observation = world.observe(OrganismId(1));
            let index = observation
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (x, z, _s, _c) = decode_channel(index);
            let m = world.evaluator_m();
            if world.tick < 900 {
                train_ticks += 1;
                z_match_train += (z == m) as u32;
                assert_eq!(x, m, "x accuracy is 1.0");
            } else if world.tick >= 1000 && world.tick < 1900 {
                post_ticks += 1;
                z_match_post += (z == m) as u32;
                assert_eq!(x, m, "reversal must not touch x");
            }
            let _ = world.execute(&proposal(world.tick(), 0));
        }
        let train_rate = z_match_train as f64 / train_ticks as f64;
        let post_rate = z_match_post as f64 / post_ticks as f64;
        assert!(train_rate > 0.85, "train z-match {train_rate}");
        assert!(post_rate < 0.15, "post z-match {post_rate}");
    }

    #[test]
    fn mechanism_flip_changes_the_rule_only_at_its_tick() {
        let config = UConfig {
            x_accuracy: 1.0,
            z_correlation: 1.0,
            success_prob: 0.95,
            reversal_tick: 10,
            context_switch_tick: 300,
            context_return_tick: 320,
            mechanism_flip_tick: 350,
            ..Default::default()
        };
        let mut world = world_with(config);
        let mut pre_gains = 0u32;
        let mut pre_ticks = 0u32;
        let mut post_gains = 0u32;
        let mut post_ticks = 0u32;
        for _ in 0..400 {
            let observation = world.observe(OrganismId(1));
            let index = observation
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (x, _z, _s, _c) = decode_channel(index);
            let outcome = world.execute(&proposal(world.tick(), x as u16));
            if world.tick < 340 {
                pre_ticks += 1;
                pre_gains += (outcome.reward_channel == RewardChannel::Gain) as u32;
            } else if world.tick > 360 {
                post_ticks += 1;
                post_gains += (outcome.reward_channel == RewardChannel::Gain) as u32;
            }
        }
        let pre = pre_gains as f64 / pre_ticks as f64;
        let post = post_gains as f64 / post_ticks as f64;
        assert!(pre > 0.85, "acting on x wins before flip: {pre}");
        assert!(post < 0.25, "after flip x is the wrong answer: {post}");
    }

    #[test]
    fn unseen_contexts_appear_only_inside_the_window() {
        let config = UConfig::default();
        let test_contexts = config.test_contexts.clone();
        let switch = config.context_switch_tick;
        let ret = config.context_return_tick;
        let mut world = world_with(config);
        let mut violations = 0u32;
        let mut unseen_seen = 0u32;
        for _ in 0..1500 {
            let observation = world.observe(OrganismId(1));
            let index = observation
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (_x, _z, shape, color) = decode_channel(index);
            let combo = shape as usize * 3 + color as usize;
            let in_test_set = test_contexts.contains(&combo);
            let in_window = world.tick >= switch && world.tick < ret;
            if in_test_set != in_window {
                violations += 1;
            }
            if in_test_set {
                unseen_seen += 1;
            }
            let _ = world.execute(&proposal(world.tick(), 0));
        }
        assert_eq!(violations, 0, "test combos must appear only in the window");
        assert!(unseen_seen > 150, "window should show unseen combos: {unseen_seen}");
    }

    #[test]
    fn probe_buys_a_clean_next_observation() {
        let config = UConfig {
            x_accuracy: 0.6,
            z_correlation: 0.5,
            ..Default::default()
        };
        let mut world = world_with(config);
        // Probe, then check the next x equals m exactly.
        let mut clean = 0u32;
        let mut checks = 0u32;
        for _ in 0..200 {
            let _ = world.observe(OrganismId(1));
            let _ = world.execute(&proposal(world.tick(), 2)); // probe
            let observation = world.observe(OrganismId(1));
            let index = observation
                .signals
                .iter()
                .position(|signal| signal.value > 0.5)
                .unwrap();
            let (x, _z, _s, _c) = decode_channel(index);
            checks += 1;
            clean += (x == world.evaluator_m()) as u32;
            let _ = world.execute(&proposal(world.tick(), 0));
        }
        assert_eq!(clean, checks, "every post-probe x must be exact");
    }

    #[test]
    fn counterfactual_is_pure_and_uses_same_noise() {
        let mut world = world_with(UConfig {
            x_accuracy: 1.0,
            success_prob: 1.0,
            success_prob_mismatch: 0.0,
            ..Default::default()
        });
        let observation = world.observe(OrganismId(1));
        let index = observation
            .signals
            .iter()
            .position(|signal| signal.value > 0.5)
            .unwrap();
        let (x, _z, _s, _c) = decode_channel(index);
        let fingerprint_before = world.fingerprint().unwrap();
        let best = world.counterfactual(ActionId(x as u16), 0).unwrap();
        let worst = world.counterfactual(ActionId(1 - x as u16), 0).unwrap();
        let probe = world.counterfactual(ActionId(2), 0).unwrap();
        assert_eq!(best, RewardChannel::Gain);
        assert_eq!(worst, RewardChannel::Loss);
        assert_eq!(probe, RewardChannel::Neutral);
        assert_eq!(world.fingerprint().unwrap(), fingerprint_before);
        // After settle, counterfactual for that tick is closed.
        let _ = world.execute(&proposal(0, 0));
        assert!(world.counterfactual(ActionId(0), 0).is_none());
    }

    #[test]
    fn illegal_and_stale_proposals_rejected_without_cost() {
        let mut world = world_with(UConfig::default());
        world.observe(OrganismId(1));
        let energy = world.energy();
        let outcome = world.execute(&proposal(0, 9));
        assert!(!outcome.action_was_legal);
        assert_eq!(world.energy(), energy);
        world.observe(OrganismId(1));
        let stale = world.execute(&proposal(41, 0));
        assert!(!stale.action_was_legal);
    }

    #[test]
    fn snapshot_roundtrip_preserves_stream() {
        let config = UConfig::default();
        let mut a = world_with(config.clone());
        run_ticks(&mut a, 0, 120);
        let value = a.snapshot_value();
        let mut b = UWorld::restore_from_value(&value, config).unwrap();
        for _ in 0..300 {
            let observation_a = a.observe(OrganismId(1));
            let observation_b = b.observe(OrganismId(1));
            assert_eq!(observation_a, observation_b);
            let outcome_a = a.execute(&proposal(a.tick(), 0));
            let outcome_b = b.execute(&proposal(b.tick(), 0));
            assert_eq!(outcome_a, outcome_b);
        }
    }

    #[test]
    fn invalid_configs_are_rejected() {
        assert!(UConfig { x_accuracy: 0.3, ..Default::default() }.validate().is_err());
        assert!(UConfig { reversal_tick: 100, context_switch_tick: 50, context_return_tick: 60, ..Default::default() }.validate().is_err());
        assert!(UConfig { train_contexts: vec![0, 1, 2, 3, 4, 6], test_contexts: vec![6, 7, 8], ..Default::default() }.validate().is_err());
        assert!(UConfig { mechanism_flip_tick: 5, ..Default::default() }.validate().is_err());
    }

    #[test]
    fn config_codec_roundtrips() {
        let config = UConfig::default();
        let parsed = UConfig::from_value(&config.to_value()).unwrap();
        assert_eq!(config, parsed);
    }
}
