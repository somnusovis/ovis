use std::path::Path;

use ovis_core::action::Outcome;
use ovis_core::ids::OrganismId;
use ovis_core::json::Value;
use ovis_core::{OvisError, Result};
use ovis_runtime::{OrganismRuntime, RuntimeSnapshot};
use ovis_store::Store;
use ovis_world::{UWorld, World, WorldSnapshot};

use crate::config::ExperimentConfig;

/// Hard cap for the on-disk evidence ledger: 256 MiB.  Reaching it stops the
/// run cleanly after a final checkpoint instead of growing unbounded.
pub const HARD_LEDGER_LIMIT_BYTES: u64 = 256 * 1024 * 1024;

/// Structured per-tick report; numbers only, no unfounded claims.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    pub tick: u64,
    pub action_id: u16,
    pub action_was_legal: bool,
    pub reward_channel: &'static str,
    pub energy: f32,
    pub brier: f64,
    pub checkpointed: bool,
    pub replay: u32,
    pub affect: (f32, f32, f32, f32),
    pub brain_spikes: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunSummary {
    pub from_tick: u64,
    pub to_tick: u64,
    pub ticks_executed: u64,
    pub mean_brier_window: Option<f64>,
    pub energy: f32,
    pub last_checkpoint_tick: Option<u64>,
    pub ledger_events: u64,
}


/// One of the two world engines, behind a single delegation surface so the
/// tick ordering, scoring and persistence stay literally the same code.
pub enum WorldBackend {
    Canary(World),
    Understanding(UWorld),
}

impl WorldBackend {
    pub fn observe(&mut self, organism_id: ovis_core::ids::OrganismId) -> ovis_core::observation::Observation {
        match self {
            WorldBackend::Canary(world) => world.observe(organism_id),
            WorldBackend::Understanding(world) => world.observe(organism_id),
        }
    }

    pub fn legal_actions(&self) -> Vec<ovis_core::action::ActionCandidate> {
        match self {
            WorldBackend::Canary(world) => world.legal_actions().to_vec(),
            WorldBackend::Understanding(world) => world.legal_actions().to_vec(),
        }
    }

    pub fn execute(&mut self, proposal: &ovis_core::action::ActionProposal) -> ovis_core::action::Outcome {
        match self {
            WorldBackend::Canary(world) => world.execute(proposal),
            WorldBackend::Understanding(world) => world.execute(proposal),
        }
    }

    pub fn take_pending_events(&mut self) -> Vec<ovis_world::WorldEvent> {
        match self {
            WorldBackend::Canary(world) => world.take_pending_events(),
            WorldBackend::Understanding(world) => world.take_pending_events(),
        }
    }

    pub fn snapshot_value(&self) -> ovis_core::json::Value {
        match self {
            WorldBackend::Canary(world) => world.snapshot().to_value(),
            WorldBackend::Understanding(world) => world.snapshot_value(),
        }
    }

    pub fn tick(&self) -> u64 {
        match self {
            WorldBackend::Canary(world) => world.tick(),
            WorldBackend::Understanding(world) => world.tick(),
        }
    }

    pub fn energy(&self) -> f32 {
        match self {
            WorldBackend::Canary(world) => world.energy(),
            WorldBackend::Understanding(world) => world.energy(),
        }
    }

    pub fn metrics(&self) -> ovis_core::json::Value {
        match self {
            WorldBackend::Canary(world) => world.metrics(),
            WorldBackend::Understanding(world) => world.snapshot_value(),
        }
    }

    /// Understanding-only facts for evidence rows.
    pub fn uvisible(&self) -> Option<ovis_world::VisibleTick> {
        match self {
            WorldBackend::Canary(_) => None,
            WorldBackend::Understanding(world) => Some(world.last_visible()),
        }
    }

    /// Understanding-only: alternative-action outcomes under this tick's
    /// pre-registered noise.  MUST be called before `execute` settles the
    /// tick (execute consumes the draw state).
    pub fn uc_alternatives(
        &self,
        chosen: ovis_core::ids::ActionId,
    ) -> Option<Vec<(u16, ovis_core::observation::RewardChannel, u8)>> {
        let WorldBackend::Understanding(world) = self else { return None };
        let tick = world.tick();
        let m = world.evaluator_m();
        let mut out = Vec::new();
        for candidate in world.legal_actions() {
            if candidate.action_id == chosen {
                continue;
            }
            if let Some(channel) = world.counterfactual(candidate.action_id, tick) {
                out.push((candidate.action_id.0, channel, m));
            }
        }
        Some(out)
    }

    /// Understanding-only value map (gain, loss, probe) for regret scoring.
    pub fn uc_values(&self) -> Option<(f32, f32, f32)> {
        let WorldBackend::Understanding(world) = self else { return None };
        let config = world.config();
        Some((config.gain_delta, config.loss_delta, config.probe_cost))
    }
}

/// Drives one world and one organism through the ordered tick contract.
///
/// Per tick: world observes -> runtime steps (prediction published first) ->
/// world re-validates and settles -> runtime scores then learns -> evidence
/// ledger -> optional checkpoint.  Nothing else mutates either side.
pub struct Session {
    world: WorldBackend,
    runtime: OrganismRuntime,
    store: Store,
    config: ExperimentConfig,
    last_checkpoint_tick: Option<u64>,
}

impl Session {
    pub fn open(directory: &Path, config: ExperimentConfig) -> Result<Session> {
        let identity = config.identity();
        let mut store = Store::open_or_init(directory, &identity)?;
        store.set_keep_checkpoints(config.budget.keep_checkpoints as usize);

        if store.has_checkpoint() {
            let (tick, last_event_seq, payload) = store.load_checkpoint()?;
            let world_value = payload
                .get("world")
                .cloned()
                .ok_or_else(|| OvisError::Storage("payload without world".into()))?;
            let runtime_value = payload
                .get("runtime")
                .cloned()
                .ok_or_else(|| OvisError::Storage("payload without runtime".into()))?;
            let world = match (&config.uworld, config.scenario.as_str()) {
                (Some(uconfig), "understanding-canary") => WorldBackend::Understanding(
                    ovis_world::UWorld::restore_from_value(&world_value, uconfig.clone())?,
                ),
                _ => WorldBackend::Canary(World::restore(
                    WorldSnapshot::from_value(&world_value)?,
                    config.world.clone(),
                )?),
            };
            let runtime = OrganismRuntime::restore(
                RuntimeSnapshot::from_value(&runtime_value)?,
                config.runtime.clone(),
            )?;
            store.prepare_ledger(last_event_seq)?;
            Ok(Session {
                world,
                runtime,
                store,
                config,
                last_checkpoint_tick: Some(tick),
            })
        } else {
            let world = match (&config.uworld, config.scenario.as_str()) {
                (Some(uconfig), "understanding-canary") => {
                    WorldBackend::Understanding(UWorld::new(uconfig.clone())?)
                }
                _ => WorldBackend::Canary(World::new(config.world.clone())?),
            };
            let runtime =
                OrganismRuntime::new(OrganismId(1), config.seed, config.runtime.clone())?;
            let mut session = Session {
                world,
                runtime,
                store,
                config,
                last_checkpoint_tick: None,
            };
            session.save_checkpoint()?;
            Ok(session)
        }
    }

    pub fn tick(&mut self) -> Result<StepReport> {
        let tick_before = self.world.tick();
        let organism = self.runtime.organism_id();

        // 1. Observation gateway (hidden truth stays inside the world).
        let observation = self.world.observe(organism);
        // 2-13. Runtime steps and publishes its prediction before any result.
        let legal: Vec<_> = self.world.legal_actions().to_vec();
        let (proposal, prediction) = self.runtime.step(&observation, &legal)?;

        let probabilities: Vec<Value> = prediction
            .predicted_outcomes
            .iter()
            .map(|entry| {
                Value::object()
                    .set("channel", entry.channel.name())
                    .set("p", entry.probability)
            })
            .collect();
        self.store.append_event(
            tick_before,
            "prediction",
            &Value::object()
                .set("id", prediction.id.0)
                .set("tick", prediction.tick)
                .set("probabilities", Value::Array(probabilities))
                .set("uncertainty", prediction.uncertainty)
                .set("evidence_count", prediction.evidence_count)
                .set("model_revision", prediction.model_revision),
        )?;
        self.store.append_event(
            tick_before,
            "proposal",
            &Value::object()
                .set("action", proposal.selected_action.0)
                .set(
                    "utilities",
                    Value::Array(
                        proposal
                            .decision_summary
                            .utilities
                            .iter()
                            .map(|utility| Value::Float(*utility))
                            .collect(),
                    ),
                )
                .set("temperature", proposal.decision_summary.temperature)
                .set("policy_revision", proposal.decision_summary.policy_revision),
        )?;

        // 15. The world re-validates and settles the proposal.  The
        // counterfactual snapshot must be taken BEFORE settling.
        let alternatives = self.world.uc_alternatives(proposal.selected_action);
        let values = self.world.uc_values();
        let outcome: Outcome = self.world.execute(&proposal);
        // 16-18. Score first, then learn, then record experience.
        let assessment = self.runtime.observe_outcome(&outcome)?;
        self.runtime.annotate_energy(self.world.energy());

        let affect = self.runtime.affect();
        let drives = self.runtime.drives();
        self.store.append_event(
            tick_before,
            "outcome",
            &Value::object()
                .set("action", outcome.action_id.0)
                .set("legal", outcome.action_was_legal)
                .set("channel", outcome.reward_channel.name())
                .set("delta", outcome.resource_delta_visible)
                .set("energy_after", self.world.energy())
                .set("brier", assessment.score.brier)
                .set(
                    "log_loss",
                    match assessment.score.log_loss {
                        Some(value) => Value::Float(value),
                        None => Value::Null,
                    },
                )
                .set("surprise", assessment.surprise)
                .set(
                    "affect",
                    Value::object()
                        .set("valence", affect.valence)
                        .set("arousal", affect.arousal)
                        .set("frustration", affect.frustration)
                        .set("relief", affect.relief),
                )
                .set(
                    "drives",
                    drives.to_value(),
                )
                .set("replay", assessment.replay_applications),
        )?;
        if let Some(brain) = self.runtime.brain_summary() {
            self.store.append_event(tick_before, "brain", &brain)?;
        }
        for event in self.world.take_pending_events() {
            self.store.append_event(
                tick_before,
                "world_event",
                &Value::object().set("event", event.name()),
            )?;
        }
        // Understanding-canary evidence rows: visible tick facts first,
        // then the evaluator-only regret row (hidden m included here is
        // evaluator-side and never fed back to the organism).
        if let Some(visible) = self.world.uvisible() {
            self.store.append_event(
                tick_before,
                "uc_tick",
                &Value::object()
                    .set("x", visible.x)
                    .set("z", visible.z)
                    .set("shape", visible.shape)
                    .set("color", visible.color)
                    .set("stage", visible.stage)
                    .set("novel_context", visible.novel_context),
            )?;
        }
        if outcome.action_was_legal {
            if let (Some(alternatives), Some((gain, loss, probe))) = (alternatives, values) {
                let value = |channel: ovis_core::observation::RewardChannel| -> f32 {
                    match channel {
                        ovis_core::observation::RewardChannel::Gain => gain,
                        ovis_core::observation::RewardChannel::Loss => loss,
                        ovis_core::observation::RewardChannel::Neutral => probe,
                    }
                };
                let realized_value = value(outcome.reward_channel);
                let mut best = realized_value;
                let mut best_alt = outcome.action_id.0;
                let mut m = 0u8;
                for (action, channel, hidden) in alternatives {
                    if value(channel) > best {
                        best = value(channel);
                        best_alt = action;
                        m = hidden;
                    }
                }
                let regret = best - realized_value;
                self.store.append_event(
                    tick_before,
                    "uc_eval",
                    &Value::object()
                        .set("regret", regret)
                        .set("best_alt", best_alt)
                        .set("m", m),
                )?;
            }
        }

        // 21. Checkpoint when due, guarded by the hard ledger budget.
        let checkpoint_every = self.config.budget.checkpoint_every_world_ticks.max(1);
        let checkpointed = self.world.tick() % checkpoint_every == 0;
        if checkpointed {
            let ledger = self.store.directory().join("events.jsonl");
            let bytes = crate::host::ledger_bytes(&ledger)?;
            if bytes > HARD_LEDGER_LIMIT_BYTES {
                self.save_checkpoint()?;
                return Err(ovis_core::OvisError::Storage(format!(
                    "evidence ledger reached {} bytes (hard limit {}); refusing to continue unbounded",
                    bytes, HARD_LEDGER_LIMIT_BYTES
                )));
            }
            self.save_checkpoint()?;
        }

        let affect = self.runtime.affect();
        Ok(StepReport {
            tick: tick_before,
            action_id: outcome.action_id.0,
            action_was_legal: outcome.action_was_legal,
            reward_channel: outcome.reward_channel.name(),
            energy: self.world.energy(),
            brier: assessment.score.brier,
            checkpointed,
            replay: assessment.replay_applications,
            affect: (affect.valence, affect.arousal, affect.frustration, affect.relief),
            brain_spikes: self
                .runtime
                .brain_summary()
                .and_then(|summary| summary.get("spikes_mean_rate").and_then(Value::as_f32)),
        })
    }

    pub fn run(
        &mut self,
        ticks: u64,
        mut progress: Option<&mut dyn FnMut(&StepReport)>,
    ) -> Result<RunSummary> {
        let from_tick = self.world.tick();
        for _ in 0..ticks {
            let report = self.tick()?;
            if let Some(callback) = progress.as_deref_mut() {
                callback(&report);
            }
        }
        Ok(self.summary(from_tick))
    }

    pub fn save_checkpoint(&mut self) -> Result<()> {
        let payload = Value::object()
            .set("world", self.world.snapshot_value())
            .set("runtime", self.runtime.snapshot()?.to_value());
        let tick = self.world.tick();
        let last_event_seq = self.store.next_seq() - 1;
        self.store.save_checkpoint(tick, last_event_seq, &payload)?;
        self.last_checkpoint_tick = Some(tick);
        Ok(())
    }

    pub fn summary(&self, from_tick: u64) -> RunSummary {
        let (events, _) = self.store.ledger_stats().unwrap_or((0, 0));
        RunSummary {
            from_tick,
            to_tick: self.world.tick(),
            ticks_executed: self.world.tick() - from_tick,
            mean_brier_window: self.runtime.mean_brier_window(),
            energy: self.world.energy(),
            last_checkpoint_tick: self.last_checkpoint_tick,
            ledger_events: events,
        }
    }

    /// Content hash over world + runtime state; deterministic across
    /// stop/resume with identical histories.
    pub fn fingerprint(&self) -> Result<String> {
        let payload = Value::object()
            .set("world", self.world.snapshot_value())
            .set("runtime", self.runtime.snapshot()?.to_value());
        let canonical = payload.to_json()?;
        Ok(ovis_store::sha256_bytes(canonical.as_bytes()))
    }

    pub fn world_tick(&self) -> u64 {
        self.world.tick()
    }

    pub fn world_metrics(&self) -> Value {
        self.world.metrics()
    }

    pub fn mean_brier(&self) -> Option<f64> {
        self.runtime.mean_brier_window()
    }

    pub fn config(&self) -> &ExperimentConfig {
        &self.config
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn stop_requested(&self) -> bool {
        self.store.stop_requested()
    }



    pub fn clear_stop_request(&self) -> Result<()> {
        self.store.clear_stop_request()
    }
}

/// Normal lifecycle rule (v2.x precedent): a clean drop checkpoints
/// immediately, so stop/resume loses nothing.  A hard kill instead loses at
/// most one checkpoint interval and the ledger tail is quarantined.
impl Drop for Session {
    fn drop(&mut self) {
        if self.world.tick() != self.last_checkpoint_tick.unwrap_or(u64::MAX) {
            let _ = self.save_checkpoint();
        }
    }
}
