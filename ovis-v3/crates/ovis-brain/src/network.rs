use ovis_core::json::Value;
use ovis_core::rng::Rng;
use ovis_core::sha256::Sha256;
use ovis_core::{OvisError, Result};

use crate::config::{BrainConfig, PlasticityMode};

/// Snapshot schema.  Bump on any incompatible state change; loaders refuse
/// mismatches instead of silently degrading.
pub const BRAIN_SNAPSHOT_SCHEMA: u32 = 4;

/// Activity and cost summary for one world tick of neural time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickActivity {
    /// Total spikes across all microsteps of the tick.
    pub spikes: u64,
    pub excitatory_spikes: u64,
    pub inhibitory_spikes: u64,
    /// Mean spike-rate trace over neurons after the tick.
    pub mean_rate_trace: f32,
    /// Neural microsteps executed.
    pub microsteps: u32,
    /// Synaptic edge traversals performed (propagation work).
    pub edge_traversals: u64,
    /// Plastic edge touches this tick (LTP+LTD pairing visits).
    pub plastic_touches: u64,
    /// Plastic touches skipped because the per-microstep budget ran out.
    pub plastic_skips: u64,
    /// Weight updates applied this tick (direct STDP or gated).
    pub weight_updates: u64,
}

/// Index ranges of the functional populations inside one network.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopulationRanges {
    pub sensory: std::ops::Range<usize>,
    pub action: std::ops::Range<usize>,
    pub prediction: std::ops::Range<usize>,
    pub error_plus: std::ops::Range<usize>,
    pub error_minus: std::ops::Range<usize>,
    pub conjunctive: std::ops::Range<usize>,
    pub hidden: std::ops::Range<usize>,
}

/// Full kernel state for checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct BrainSnapshot {
    pub schema: u32,
    pub microstep: u64,
    pub membrane: Vec<f32>,
    pub adaptation: Vec<f32>,
    pub threshold_base: Vec<f32>,
    pub refractory_until: Vec<u64>,
    pub rate_trace: Vec<f32>,
    /// Low-pass of the membrane potential (legacy readout; spike resets
    /// bias it, see limitations).
    pub membrane_trace: Vec<f32>,
    /// Low-pass of the pre-integration input current: the clean analog
    /// synaptic drive without reset artifacts.
    pub drive_trace: Vec<f32>,
    pub pre_trace: Vec<f32>,
    pub post_trace: Vec<f32>,
    pub spikes_total: Vec<u64>,
    pub input_current: Vec<f32>,
    pub last_spikes: Vec<u32>,
    /// CSR out-index: source offsets plus flat edge list (target, weight).
    pub offsets: Vec<u32>,
    pub edge_target: Vec<u32>,
    pub edge_weight: Vec<f32>,
    /// CSR in-index into the same flat edge list (extra ~4 B/edge).
    pub in_offsets: Vec<u32>,
    pub in_edges: Vec<u32>,
    /// Per-edge eligibility trace and the microstep it was last written.
    pub eligibility: Vec<f32>,
    pub eligibility_ts: Vec<u64>,
    pub rng: [u64; 4],
}

impl BrainSnapshot {
    pub fn to_value(&self) -> Value {
        let f32s = |values: &[f32]| {
            Value::Array(values.iter().map(|v| Value::Float(*v as f64)).collect())
        };
        let u64s = |values: &[u64]| {
            Value::Array(values.iter().map(|v| Value::Int(*v as i64)).collect())
        };
        let rng = Value::Array(
            self.rng.iter().map(|word| Value::Str(word.to_string())).collect(),
        );
        Value::object()
            .set("schema", self.schema)
            .set("microstep", self.microstep)
            .set("membrane", f32s(&self.membrane))
            .set("adaptation", f32s(&self.adaptation))
            .set("threshold_base", f32s(&self.threshold_base))
            .set("refractory_until", u64s(&self.refractory_until))
            .set("rate_trace", f32s(&self.rate_trace))
            .set("membrane_trace", f32s(&self.membrane_trace))
            .set("drive_trace", f32s(&self.drive_trace))
            .set("pre_trace", f32s(&self.pre_trace))
            .set("post_trace", f32s(&self.post_trace))
            .set("spikes_total", u64s(&self.spikes_total))
            .set("input_current", f32s(&self.input_current))
            .set(
                "last_spikes",
                Value::Array(
                    self.last_spikes.iter().map(|id| Value::Int(*id as i64)).collect(),
                ),
            )
            .set(
                "offsets",
                u64s(&self.offsets.iter().map(|v| *v as u64).collect::<Vec<_>>()),
            )
            .set(
                "edge_target",
                u64s(&self.edge_target.iter().map(|v| *v as u64).collect::<Vec<_>>()),
            )
            .set("edge_weight", f32s(&self.edge_weight))
            .set(
                "in_offsets",
                u64s(&self.in_offsets.iter().map(|v| *v as u64).collect::<Vec<_>>()),
            )
            .set(
                "in_edges",
                u64s(&self.in_edges.iter().map(|v| *v as u64).collect::<Vec<_>>()),
            )
            .set("eligibility", f32s(&self.eligibility))
            .set("eligibility_ts", u64s(&self.eligibility_ts))
            .set("rng", rng)
    }

    pub fn from_value(value: &Value) -> Result<BrainSnapshot> {
        let schema = value
            .get("schema")
            .and_then(Value::as_u64)
            .ok_or_else(|| OvisError::Storage("brain snapshot.schema missing".into()))?;
        if schema != BRAIN_SNAPSHOT_SCHEMA as u64 {
            return Err(OvisError::Identity(format!(
                "brain snapshot schema {schema} != {BRAIN_SNAPSHOT_SCHEMA}"
            )));
        }
        let floats = |key: &str| -> Result<Vec<f32>> {
            value
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| OvisError::Storage(format!("brain snapshot.{key} missing")))?
                .iter()
                .map(|entry| {
                    entry
                        .as_f64()
                        .map(|number| number as f32)
                        .ok_or_else(|| OvisError::Storage(format!("brain snapshot.{key} entry")))
                })
                .collect()
        };
        let uints = |key: &str| -> Result<Vec<u64>> {
            value
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| OvisError::Storage(format!("brain snapshot.{key} missing")))?
                .iter()
                .map(|entry| {
                    entry
                        .as_u64()
                        .ok_or_else(|| OvisError::Storage(format!("brain snapshot.{key} entry")))
                })
                .collect()
        };
        let rng = value
            .get("rng")
            .and_then(Value::as_array)
            .ok_or_else(|| OvisError::Storage("brain snapshot.rng missing".into()))?
            .iter()
            .map(|word| match word {
                Value::Str(text) => text
                    .parse::<u64>()
                    .map_err(|_| OvisError::Storage("brain rng word".into())),
                other => other
                    .as_u64()
                    .ok_or_else(|| OvisError::Storage("brain rng word".into())),
            })
            .collect::<Result<Vec<u64>>>()?;
        if rng.len() != 4 {
            return Err(OvisError::Storage("brain rng must have 4 words".into()));
        }
        let mut rng_state = [0u64; 4];
        rng_state.copy_from_slice(&rng);
        Ok(BrainSnapshot {
            schema: BRAIN_SNAPSHOT_SCHEMA,
            microstep: value
                .get("microstep")
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Storage("brain microstep missing".into()))?,
            membrane: floats("membrane")?,
            adaptation: floats("adaptation")?,
            threshold_base: floats("threshold_base")?,
            refractory_until: uints("refractory_until")?,
            rate_trace: floats("rate_trace")?,
            membrane_trace: floats("membrane_trace")?,
            drive_trace: floats("drive_trace")?,
            pre_trace: floats("pre_trace")?,
            post_trace: floats("post_trace")?,
            spikes_total: uints("spikes_total")?,
            input_current: floats("input_current")?,
            last_spikes: uints("last_spikes")?
                .into_iter()
                .map(|id| id as u32)
                .collect(),
            offsets: uints("offsets")?.into_iter().map(|v| v as u32).collect(),
            edge_target: uints("edge_target")?.into_iter().map(|v| v as u32).collect(),
            edge_weight: floats("edge_weight")?,
            in_offsets: uints("in_offsets")?.into_iter().map(|v| v as u32).collect(),
            in_edges: uints("in_edges")?.into_iter().map(|v| v as u32).collect(),
            eligibility: floats("eligibility")?,
            eligibility_ts: uints("eligibility_ts")?,
            rng: rng_state,
        })
    }
}

/// The spiking network.  All state is plain Vec<f32>/Vec<u32> (structure of
/// arrays); connectivity is CSR ordered by source neuron, with a second
/// CSR in-index over the same flat edge list for post-spike plasticity.
pub struct Network {
    config: BrainConfig,
    num_neurons: usize,
    num_excitatory: usize,
    /// CSR out-index.
    offsets: Vec<u32>,
    edge_target: Vec<u32>,
    edge_weight: Vec<f32>,
    /// CSR in-index: in_edges[in_offsets[j]..in_offsets[j+1]] lists edge ids
    /// whose target is j.
    in_offsets: Vec<u32>,
    in_edges: Vec<u32>,
    /// Per-edge eligibility trace and the microstep it was last written.
    eligibility: Vec<f32>,
    eligibility_ts: Vec<u64>,
    membrane: Vec<f32>,
    adaptation: Vec<f32>,
    /// Per-neuron nominal thresholds (homeostasis adjusts these).
    threshold_base: Vec<f32>,
    refractory_until: Vec<u64>,
    rate_trace: Vec<f32>,
    membrane_trace: Vec<f32>,
    drive_trace: Vec<f32>,
    pre_trace: Vec<f32>,
    post_trace: Vec<f32>,
    spikes_total: Vec<u64>,
    input_current: Vec<f32>,
    last_spikes: Vec<u32>,
    /// Input currents held for the whole world tick (re-applied every
    /// microstep by `world_tick`); set through `forward`.
    tick_input: Vec<f32>,
    microstep: u64,
    rng: Rng,
    // Cost and drift bookkeeping: lifetime totals plus per-tick views.
    edge_traversals_total: u64,
    plastic_touches_total: u64,
    plastic_skips_total: u64,
    weight_updates_total: u64,
    weight_drift_abs_sum: f64,
    spikes_this_tick: u64,
    excitatory_spikes_this_tick: u64,
    inhibitory_spikes_this_tick: u64,
    edge_traversals_this_tick: u64,
    plastic_touches_this_tick: u64,
    plastic_skips_this_tick: u64,
    weight_updates_this_tick: u64,
}

impl Network {
    pub fn new(config: BrainConfig, world_seed: u64) -> Result<Self> {
        config.validate()?;
        let num_neurons = config.num_neurons;
        let num_excitatory = (config.excitatory_ratio * num_neurons as f64).round() as usize;
        let mut rng = Rng::seed_from_u64(brain_seed(world_seed));
        let mut offsets: Vec<u32> = Vec::with_capacity(num_neurons + 1);
        let mut edge_target: Vec<u32> = Vec::new();
        let mut edge_weight: Vec<f32> = Vec::new();
        let probability = config.connection_probability;
        // With the structured projection on, P is a pure afferent readout
        // layer: no random edges may target it (drive = designed S/A/C
        // projection + bias only) AND no random edges may LEAVE it — a
        // P ->(random)-> C ->(projection)-> P loop is a positive feedback
        // whose gain arbitrarily selects and amplifies one channel,
        // independent of the error gates.
        let readout_ranges = if config.structured_readout_projection {
            Some(population_ranges_from(&config, num_neurons))
        } else {
            None
        };
        offsets.push(0u32);
        for source in 0..num_neurons {
            let source_is_excitatory = source < num_excitatory;
            for target in 0..num_neurons {
                if target == source {
                    continue;
                }
                if let Some(ranges) = &readout_ranges {
                    // The designed pathway S/A/C -> P is purely afferent:
                    // input populations receive no recurrent edges (the H
                    // background storm would otherwise ignite idle input
                    // neurons, membrane equilibrium being 10x the input),
                    // and P sends no random edges (no feedback loops).
                    let afferent_target = ranges.sensory.contains(&target)
                        || ranges.action.contains(&target)
                        || ranges.conjunctive.contains(&target)
                        || ranges.prediction.contains(&target);
                    if afferent_target || ranges.prediction.contains(&source) {
                        continue;
                    }
                }
                if rng.next_f64() < probability {
                    if edge_target.len() >= config.max_synapses {
                        return Err(OvisError::Config(format!(
                            "generated connectivity exceeds max_synapses {}",
                            config.max_synapses
                        )));
                    }
                    edge_target.push(target as u32);
                    let magnitude = config.weight_init_min
                        + rng.next_f64() as f32 * (config.weight_init_max - config.weight_init_min);
                    edge_weight.push(if source_is_excitatory { magnitude } else { -magnitude });
                }
            }
            offsets.push(edge_target.len() as u32);
        }
        // Plan §5 dedicated plastic projection: every S and A neuron connects
        // to every P neuron (sources are the lowest indices, so appending
        // per-source keeps the out-CSR sorted).
        if config.structured_readout_projection {
            let ranges = population_ranges_from(&config, num_neurons);
            let is_source = |neuron: usize| {
                ranges.sensory.contains(&neuron)
                    || ranges.action.contains(&neuron)
                    || ranges.conjunctive.contains(&neuron)
            };
            let mut merged_target: Vec<u32> = Vec::new();
            let mut merged_weight: Vec<f32> = Vec::new();
            let mut new_offsets: Vec<u32> = Vec::with_capacity(num_neurons + 1);
            new_offsets.push(0);
            for source in 0..num_neurons {
                for edge in offsets[source] as usize..offsets[source + 1] as usize {
                    merged_target.push(edge_target[edge]);
                    merged_weight.push(edge_weight[edge]);
                }
                if is_source(source) {
                    for target in ranges.prediction.clone() {
                        if merged_target.len() >= config.max_synapses {
                            return Err(OvisError::Config(format!(
                                "structured projection exceeds max_synapses {}",
                                config.max_synapses
                            )));
                        }
                        let magnitude = config.weight_init_min
                            + rng.next_f64() as f32
                                * (config.weight_init_max - config.weight_init_min);
                        merged_target.push(target as u32);
                        merged_weight.push(magnitude);
                    }
                }
                new_offsets.push(merged_target.len() as u32);
            }
            offsets = new_offsets;
            edge_target = merged_target;
            edge_weight = merged_weight;
        }
        let (in_offsets, in_edges) = build_in_index(num_neurons, &offsets, &edge_target);
        let num_synapses = edge_target.len();
        let initial_threshold = config.threshold_base;
        Ok(Network {
            config,
            num_neurons,
            num_excitatory,
            offsets,
            edge_target,
            edge_weight,
            in_offsets,
            in_edges,
            eligibility: vec![0.0; num_synapses],
            eligibility_ts: vec![0; num_synapses],
            membrane: vec![0.0; num_neurons],
            adaptation: vec![0.0; num_neurons],
            threshold_base: vec![initial_threshold; num_neurons],
            refractory_until: vec![0; num_neurons],
            rate_trace: vec![0.0; num_neurons],
            membrane_trace: vec![0.0; num_neurons],
            drive_trace: vec![0.0; num_neurons],
            pre_trace: vec![0.0; num_neurons],
            post_trace: vec![0.0; num_neurons],
            spikes_total: vec![0; num_neurons],
            input_current: vec![0.0; num_neurons],
            last_spikes: Vec::new(),
            tick_input: Vec::new(),
            microstep: 0,
            rng,
            edge_traversals_total: 0,
            plastic_touches_total: 0,
            plastic_skips_total: 0,
            weight_updates_total: 0,
            weight_drift_abs_sum: 0.0,
            spikes_this_tick: 0,
            excitatory_spikes_this_tick: 0,
            inhibitory_spikes_this_tick: 0,
            edge_traversals_this_tick: 0,
            plastic_touches_this_tick: 0,
            plastic_skips_this_tick: 0,
            weight_updates_this_tick: 0,
        })
    }

    pub fn config(&self) -> &BrainConfig {
        &self.config
    }

    pub fn num_neurons(&self) -> usize {
        self.num_neurons
    }

    pub fn num_synapses(&self) -> usize {
        self.edge_target.len()
    }

    pub fn num_excitatory(&self) -> usize {
        self.num_excitatory
    }

    pub fn is_excitatory(&self, neuron: usize) -> bool {
        neuron < self.num_excitatory
    }

    pub fn microstep_count(&self) -> u64 {
        self.microstep
    }

    pub fn mean_rate_trace(&self) -> f32 {
        if self.num_neurons == 0 {
            return 0.0;
        }
        self.rate_trace.iter().sum::<f32>() / self.num_neurons as f32
    }

    pub fn membrane(&self, neuron: usize) -> f32 {
        self.membrane[neuron]
    }

    pub fn rate_trace(&self, neuron: usize) -> f32 {
        self.rate_trace[neuron]
    }

    pub fn spikes_total_of(&self, neuron: usize) -> u64 {
        self.spikes_total[neuron]
    }

    pub fn threshold_base_of(&self, neuron: usize) -> f32 {
        self.threshold_base[neuron]
    }

    /// Functional population index ranges (S | A | P | E+ | E- | H).
    pub fn population_ranges(&self) -> PopulationRanges {
        population_ranges_from(&self.config, self.num_neurons)
    }

    /// Conjunctive neuron id for one (signal, action-index) pair; the rest
    /// action occupies the last index of each signal's row.
    pub fn conjunctive_neuron(&self, signal: u8, action_index: u8) -> Option<usize> {
        if !self.config.conjunctive_inputs {
            return None;
        }
        let ranges = self.population_ranges();
        let row = (signal as usize).min(self.config.num_signals - 1);
        let column = if action_index == u8::MAX {
            self.config.num_actions
        } else {
            (action_index as usize).min(self.config.num_actions)
        };
        Some(ranges.conjunctive.start + row * (self.config.num_actions + 1) + column)
    }

    /// Averaged, clamped prediction traces over the P population; entry i is
    /// the network's current expectation of reward channel i.
    pub fn read_prediction_traces(&self) -> Vec<f32> {
        let ranges = self.population_ranges();
        let per_channel = self.config.prediction_neurons_per_channel;
        (0..3)
            .map(|channel| {
                let start = ranges.prediction.start + channel * per_channel;
                let neurons = &self.rate_trace[start..start + per_channel];
                let mean = neurons.iter().sum::<f32>() / per_channel as f32;
                mean.clamp(0.0, 1.0)
            })
            .collect()
    }

    /// Averaged synaptic-drive trace over the P population per channel —
    /// the clean analog readout: the plastic projection's weighted sum,
    /// unpolluted by spike resets.
    pub fn read_prediction_drive(&self) -> Vec<f32> {
        let ranges = self.population_ranges();
        let per_channel = self.config.prediction_neurons_per_channel;
        (0..3)
            .map(|channel| {
                let start = ranges.prediction.start + channel * per_channel;
                let neurons = &self.drive_trace[start..start + per_channel];
                neurons.iter().sum::<f32>() / per_channel as f32
            })
            .collect()
    }

    /// Raw prediction values under the chosen readout source.
    pub fn read_prediction_values(&self, drive: bool) -> Vec<f32> {
        if drive {
            self.read_prediction_drive()
        } else {
            self.read_prediction_traces()
        }
    }

    /// Read-only prediction probe: run the microstep batch on a cloned state
    /// and discard every learning side effect.  Used for candidate-action
    /// evaluation; the real forward happens afterwards with retention.
    /// Run one tick printing, per microstep, every nonzero current on the
    /// P population and the identities of spiking sources feeding P.
    /// Diagnostic only.
    pub fn debug_forward_dump(&mut self, input: &[f32]) -> String {
        let snapshot = self.snapshot();
        let ranges = self.population_ranges();
        let _ = self.push_input(input);
        let mut report = String::new();
        for step in 0..self.config.microsteps_per_world_tick {
            if !self.tick_input.is_empty() {
                let tick = self.tick_input.clone();
                let _ = self.push_input(&tick);
            }
            self.microstep();
            let mut currents = Vec::new();
            for (offset, value) in self
                .input_current
                .iter()
                .enumerate()
                .take(0)
            {
                let _ = (offset, value);
            }
            // Report P membrane/trace after the step plus who spiked this ms.
            let spikes: Vec<String> = self
                .last_spikes
                .iter()
                .map(|id| {
                    let id = *id as usize;
                    let group = if ranges.sensory.contains(&id) {
                        "S"
                    } else if ranges.action.contains(&id) {
                        "A"
                    } else if ranges.prediction.contains(&id) {
                        "P"
                    } else if ranges.error_plus.contains(&id) {
                        "E+"
                    } else if ranges.error_minus.contains(&id) {
                        "E-"
                    } else if ranges.conjunctive.contains(&id) {
                        "C"
                    } else {
                        "H"
                    };
                    format!("{group}{id}")
                })
                .collect();
            let p_current: Vec<String> = ranges
                .prediction
                .clone()
                .map(|neuron| format!("{:.2}", self.membrane_trace[neuron]))
                .collect();
            currents.extend(p_current);
            report.push_str(&format!(
                "ms{} spiked[{}] P_membrane_traces=[{}]
",
                step + 1,
                spikes.join(","),
                currents.join(",")
            ));
        }
        let _ = Network::restore(snapshot, self.config.clone()).map(|_| ());
        report
    }

    /// Scan the S/A/C -> P projection for anomalies: negative weights,
    /// per-channel weight sums, and live P drive traces.
    pub fn debug_projection_audit(&self) -> (i64, Vec<f32>, Vec<f32>) {
        let ranges = self.population_ranges();
        let mut negatives = 0i64;
        let mut channel_sums = vec![0.0f32; 3];
        let per_channel = self.config.prediction_neurons_per_channel;
        for source in 0..self.num_neurons {
            for (_target, weight) in self.out_edges(source) {
                let target = _target as usize;
                if ranges.prediction.contains(&target) {
                    if weight < 0.0 {
                        negatives += 1;
                    }
                    channel_sums[(target - ranges.prediction.start) / per_channel] += weight;
                }
            }
        }
        let p_drives: Vec<f32> = ranges
            .prediction
            .clone()
            .map(|neuron| self.drive_trace[neuron])
            .collect();
        (negatives, channel_sums, p_drives)
    }

    /// Zero the synaptic-drive trace so the next readout reflects only the
    /// currently presented input, not the low-pass history of previous
    /// contexts (the trace's 0.98 decay would otherwise swamp a 4-microstep
    /// probe with ~92% stale context).
    pub fn clear_drive_trace(&mut self) {
        for value in &mut self.drive_trace {
            *value = 0.0;
        }
    }

    pub fn predict_probe(&mut self, input: &[f32], drive: bool) -> Result<Vec<f32>> {
        let snapshot = self.snapshot();
        // Lifetime bookkeeping is not neural state; keep it across the probe.
        let (touches, skips, updates, drift) = (
            self.plastic_touches_total,
            self.plastic_skips_total,
            self.weight_updates_total,
            self.weight_drift_abs_sum,
        );
        let traversals = self.edge_traversals_total;
        self.push_input(input)?;
        let _ = self.world_tick();
        let prediction = self.read_prediction_values(drive);
        let restored = Network::restore(snapshot, self.config.clone())?;
        *self = restored;
        self.plastic_touches_total = touches;
        self.plastic_skips_total = skips;
        self.weight_updates_total = updates;
        self.weight_drift_abs_sum = drift;
        self.edge_traversals_total = traversals;
        Ok(prediction)
    }

    /// Real forward pass that keeps state (and learning) intact.  The input
    /// persists across every microstep of the tick.  When `guard_drive` is
    /// set the synaptic-drive trace is restored afterwards — used for the
    /// error-injection forward so teaching currents never pollute the
    /// readout's state estimate.
    pub fn forward_guarded(&mut self, input: &[f32], guard_drive: bool) -> Result<TickActivity> {
        let saved = if guard_drive {
            Some(self.drive_trace.clone())
        } else {
            None
        };
        let activity = self.forward(input)?;
        if let Some(saved) = saved {
            self.drive_trace = saved;
        }
        Ok(activity)
    }

    pub fn forward(&mut self, input: &[f32]) -> Result<TickActivity> {
        if input.len() != self.num_neurons {
            return Err(OvisError::Protocol(format!(
                "input length {} does not match neuron count {}",
                input.len(),
                self.num_neurons
            )));
        }
        self.tick_input = input.to_vec();
        Ok(self.world_tick())
    }

    /// Forward whose drive readout reflects only this tick's input.
    pub fn forward_with_fresh_drive(&mut self, input: &[f32]) -> Result<TickActivity> {
        self.clear_drive_trace();
        self.forward(input)
    }

    /// Third-factor gate keyed by TARGET neuron; gates are clamped to
    /// [-1, 1].  Edges whose target gate is zero keep their eligibility
    /// untouched, so error-driven updates stay restricted to the designed
    /// local circuit (the caller zeroes gates outside the P population).
    pub fn apply_modulation_per_target(&mut self, gates: &[f32]) -> (u64, f64) {
        if !self.config.plasticity_mode.eligibility_enabled() {
            return (0, 0.0);
        }
        let now = self.microstep;
        let learning_rate = self.config.learning_rate;
        let updates_before = self.weight_updates_total;
        let drift_before = self.weight_drift_abs_sum;
        let ranges = population_ranges_from(&self.config, self.num_neurons);
        for edge in 0..self.edge_weight.len() {
            let target = self.edge_target[edge] as usize;
            let Some(raw) = gates.get(target) else { continue };
            let gate = raw.clamp(-1.0, 1.0);
            if gate == 0.0 {
                continue;
            }
            // Local-circuit restriction (plan §5): the error gate may only
            // rewire the DESIGNED prediction projection (S/A/C -> P).
            // Hidden and error populations keep their fixed random synapses
            // — an ungated H->P pathway would grow unbounded and drown the
            // normalised projection.
            let source = self.edge_source_of(edge) as usize;
            let in_projection = ranges.sensory.contains(&source)
                || ranges.action.contains(&source)
                || ranges.conjunctive.contains(&source);
            if !in_projection {
                continue;
            }
            let eligibility = self.eligibility_at(edge, now);
            if eligibility == 0.0 {
                continue;
            }
            // Postsynaptic rate normalisation: eligibility grows with the
            // post neuron's firing rate, i.e. with its own weight — a
            // Hebbian rich-get-richer loop.  Dividing by the rate trace
            // equalises the effective learning rate across channels without
            // biasing the equilibrium.
            let post_rate = self.rate_trace[target].max(1e-3);
            let normaliser = (0.33 / post_rate).clamp(0.25, 4.0);
            self.change_weight(edge, learning_rate * gate * eligibility * normaliser);
            self.eligibility[edge] = 0.0;
        }
        if self.config.projection_competition {
            // Scale the uniform-reply by the mean |gate|: with large errors
            // the pull is strong; near the truth it vanishes, so both forces
            // shrink together and the learned contrast can reach the true
            // distribution instead of stopping short.
            let mean_abs_gate = if gates.is_empty() {
                0.0
            } else {
                gates.iter().map(|g| g.abs()).sum::<f32>() / gates.len() as f32
            };
            self.compete_projection(mean_abs_gate.clamp(0.0, 1.0));
        }
        (
            self.weight_updates_total - updates_before,
            self.weight_drift_abs_sum - drift_before,
        )
    }

    /// Test/probe helpers for hand-built topologies.
    pub fn debug_last_spikes(&self) -> Vec<u32> {
        self.last_spikes.clone()
    }

    pub fn debug_eligibility(&mut self, edge: usize, now: u64) -> f32 {
        self.eligibility_at(edge, now)
    }

    pub fn debug_membrane(&self, neuron: usize) -> f32 {
        self.membrane[neuron]
    }

    pub fn force_edge(&mut self, source: usize, target: u32, weight: f32) {
        let position = self.offsets[source + 1] as usize;
        self.edge_target.insert(position, target);
        self.edge_weight.insert(position, weight);
        for slot in source + 1..self.offsets.len() {
            self.offsets[slot] += 1;
        }
        let (in_offsets, in_edges) = build_in_index(
            self.num_neurons,
            &self.offsets,
            &self.edge_target,
        );
        self.in_offsets = in_offsets;
        self.in_edges = in_edges;
        let count = self.edge_weight.len();
        self.eligibility = vec![0.0; count];
        self.eligibility_ts = vec![0; count];
    }

    pub fn set_in_index(&mut self, in_offsets: Vec<u32>, in_edges: Vec<u32>) {
        self.in_offsets = in_offsets;
        self.in_edges = in_edges;
    }

    pub fn reset_plasticity_arrays(&mut self, num_edges: usize) {
        self.eligibility = vec![0.0; num_edges];
        self.eligibility_ts = vec![0; num_edges];
    }

    /// Out-edges of one neuron (for tests and later plasticity code).
    pub fn out_edges(&self, source: usize) -> impl Iterator<Item = (u32, f32)> + '_ {
        let start = self.offsets[source] as usize;
        let end = self.offsets[source + 1] as usize;
        self.edge_target[start..end]
            .iter()
            .zip(&self.edge_weight[start..end])
            .map(|(target, weight)| (*target, *weight))
    }

    pub fn weight_of_edge(&self, edge: usize) -> f32 {
        self.edge_weight[edge]
    }

    pub fn edge_target_of(&self, edge: usize) -> u32 {
        self.edge_target[edge]
    }

    /// Lifetime totals for evidence recording: (touches, skips, updates,
    /// cumulative |delta w|).
    pub fn plasticity_stats(&self) -> (u64, u64, u64, f64) {
        (
            self.plastic_touches_total,
            self.plastic_skips_total,
            self.weight_updates_total,
            self.weight_drift_abs_sum,
        )
    }

    /// Inject external currents (one entry per neuron, same units as
    /// membrane).  They persist for the microsteps of the current world tick.
    pub fn push_input(&mut self, currents: &[f32]) -> Result<()> {
        if currents.len() != self.num_neurons {
            return Err(OvisError::Protocol(format!(
                "input length {} does not match neuron count {}",
                currents.len(),
                self.num_neurons
            )));
        }
        let scale = self.config.input_scale;
        for (accumulator, current) in self.input_current.iter_mut().zip(currents) {
            *accumulator += current * scale;
        }
        Ok(())
    }

    /// Run the configured number of microsteps for one world tick and return
    /// the tick's activity summary.  When `forward` set a tick input, it is
    /// re-applied at every microstep of the tick.
    pub fn world_tick(&mut self) -> TickActivity {
        let microsteps = self.config.microsteps_per_world_tick;
        for _ in 0..microsteps {
            if !self.tick_input.is_empty() {
                let input = self.tick_input.clone();
                self.push_input(&input).expect("tick input length checked by forward");
            }
            self.microstep();
        }
        self.tick_input.clear();
        let activity = TickActivity {
            spikes: self.spikes_this_tick,
            excitatory_spikes: self.excitatory_spikes_this_tick,
            inhibitory_spikes: self.inhibitory_spikes_this_tick,
            mean_rate_trace: self.mean_rate_trace(),
            microsteps,
            edge_traversals: self.edge_traversals_this_tick,
            plastic_touches: self.plastic_touches_this_tick,
            plastic_skips: self.plastic_skips_this_tick,
            weight_updates: self.weight_updates_this_tick,
        };
        self.spikes_this_tick = 0;
        self.excitatory_spikes_this_tick = 0;
        self.inhibitory_spikes_this_tick = 0;
        self.edge_traversals_this_tick = 0;
        self.plastic_touches_this_tick = 0;
        self.plastic_skips_this_tick = 0;
        self.weight_updates_this_tick = 0;
        activity
    }

    /// One neural microstep in the fixed order: propagate -> integrate/leak
    /// -> adapt threshold -> spike/reset -> traces -> local plasticity ->
    /// homeostasis.
    pub fn microstep(&mut self) {
        self.microstep += 1;
        let now = self.microstep;

        // 1-2. Synaptic propagation from the previous microstep's spikes
        // (transmission delay of exactly one microstep).
        let spiked: Vec<u32> = std::mem::take(&mut self.last_spikes);
        for source in &spiked {
            let start = self.offsets[*source as usize] as usize;
            let end = self.offsets[*source as usize + 1] as usize;
            for edge in start..end {
                self.input_current[self.edge_target[edge] as usize] += self.edge_weight[edge];
            }
            self.edge_traversals_total += (end - start) as u64;
            self.edge_traversals_this_tick += (end - start) as u64;
        }

        // 3-6. Per-neuron state update in index order.
        let config = self.config.clone();
        for neuron in 0..self.num_neurons {
            let current = self.input_current[neuron];
            // Synaptic-drive trace: the readout is refreshed per tick
            // (clear + 4 microsteps), so it needs a FAST increment — the
            // 0.98 rate-trace decay would admit only ~8% of the actual
            // drive.  0.6 converges ~94% within one tick.
            self.drive_trace[neuron] =
                self.drive_trace[neuron] * 0.6 + 0.4 * current;
            self.input_current[neuron] = 0.0;
            let mut membrane = self.membrane[neuron] * config.membrane_decay + current;

            self.adaptation[neuron] *= config.adaptation_decay;
            let threshold = self.threshold_base[neuron] + self.adaptation[neuron];

            let spiked_now = membrane >= threshold && now > self.refractory_until[neuron];
            if spiked_now {
                membrane = config.reset_potential;
                let ranges = population_ranges_from(&config, self.num_neurons);
                let increment = if ranges.prediction.contains(&neuron) {
                    config.adaptation_increment * config.prediction_adaptation_scale
                } else {
                    config.adaptation_increment
                };
                self.adaptation[neuron] += increment;
                self.refractory_until[neuron] = now + config.refractory_microsteps as u64;
                self.spikes_total[neuron] += 1;
                self.last_spikes.push(neuron as u32);
                self.spikes_this_tick += 1;
                if neuron < self.num_excitatory {
                    self.excitatory_spikes_this_tick += 1;
                } else {
                    self.inhibitory_spikes_this_tick += 1;
                }
            }
            self.membrane[neuron] = membrane;
            // Analog state estimate: low-pass the membrane (spike resets
            // barely dent it) so the readout can see input-drive contrast.
            self.membrane_trace[neuron] = self.membrane_trace[neuron]
                * config.trace_decay
                + (1.0 - config.trace_decay) * membrane;
            // Normalised leaky trace: its equilibrium equals the per-microstep
            // spike probability, so later homeostasis targets (e.g. 0.05)
            // are dimensionally meaningful.
            self.rate_trace[neuron] = self.rate_trace[neuron] * config.trace_decay
                + if spiked_now { 1.0 - config.trace_decay } else { 0.0 };
        }

        // 7. Local plasticity from this microstep's spikes.  The pre/post
        // traces still hold the values from before these spikes, so the
        // pairing stays causal.
        if config.plasticity_mode != PlasticityMode::Off {
            self.apply_pairing(&spiked, now);
        }

        // Decay and increment the pairing traces after plasticity.
        for neuron in 0..self.num_neurons {
            self.pre_trace[neuron] *= config.stdp_trace_decay;
            self.post_trace[neuron] *= config.stdp_trace_decay;
        }
        for neuron in &spiked {
            self.pre_trace[*neuron as usize] += 1.0 - config.stdp_trace_decay;
            self.post_trace[*neuron as usize] += 1.0 - config.stdp_trace_decay;
        }

        // 8. Single-factor homeostasis on its configured cadence.
        if config.homeostasis_enabled
            && now % config.homeostasis_interval_microsteps as u64 == 0
        {
            self.apply_homeostasis();
        }
    }

    /// Pairwise STDP over this microstep's spikes.  Direct mode writes
    /// weights immediately; gated modes accumulate eligibility that only
    /// turns into weight change when `apply_modulation` gates it.
    fn apply_pairing(&mut self, spiked: &[u32], now: u64) {
        let config = self.config.clone();
        let direct = config.plasticity_mode.direct_stdp();
        let gated = config.plasticity_mode.eligibility_enabled();
        let mut budget = config.plasticity_edge_budget_per_microstep;

        // LTP: post spike j potentiates inputs from pres that fired recently.
        for post in spiked {
            let post = *post as usize;
            let start = self.in_offsets[post] as usize;
            let end = self.in_offsets[post + 1] as usize;
            for position in start..end {
                if budget == 0 {
                    self.plastic_skips_total += 1;
                    self.plastic_skips_this_tick += 1;
                    continue;
                }
                budget -= 1;
                self.plastic_touches_total += 1;
                self.plastic_touches_this_tick += 1;
                let edge = self.in_edges[position] as usize;
                let pre = self.edge_source_of(edge) as usize;
                let strength = config.stdp_a_plus * self.pre_trace[pre];
                if strength == 0.0 {
                    continue;
                }
                if direct {
                    self.change_weight(edge, config.learning_rate * strength);
                } else if gated {
                    self.add_eligibility(edge, strength, now);
                }
            }
        }

        // LTD: pre spike i depresses outputs onto posts that fired recently.
        for pre in spiked {
            let pre = *pre as usize;
            let start = self.offsets[pre] as usize;
            let end = self.offsets[pre + 1] as usize;
            for edge in start..end {
                if budget == 0 {
                    self.plastic_skips_total += 1;
                    self.plastic_skips_this_tick += 1;
                    continue;
                }
                budget -= 1;
                self.plastic_touches_total += 1;
                self.plastic_touches_this_tick += 1;
                let target = self.edge_target[edge] as usize;
                let strength = config.stdp_a_minus * self.post_trace[target];
                if strength == 0.0 {
                    continue;
                }
                if direct {
                    self.change_weight(edge, -config.learning_rate * strength);
                } else if gated {
                    self.add_eligibility(edge, -strength, now);
                }
            }
        }
    }

    /// Source neuron of an edge, recovered from the out-CSR.
    fn edge_source_of(&self, edge: usize) -> u32 {
        let mut low = 0usize;
        let mut high = self.offsets.len() - 1;
        while low + 1 < high {
            let middle = (low + high) / 2;
            if (self.offsets[middle] as usize) <= edge {
                low = middle;
            } else {
                high = middle;
            }
        }
        low as u32
    }

    /// Lazily decayed eligibility of one edge at `now`.
    fn eligibility_at(&mut self, edge: usize, now: u64) -> f32 {
        let age = now.saturating_sub(self.eligibility_ts[edge]);
        let decayed = self.eligibility[edge] * self.config.eligibility_decay.powi(age as i32);
        self.eligibility[edge] = decayed;
        self.eligibility_ts[edge] = now;
        decayed
    }

    fn add_eligibility(&mut self, edge: usize, increment: f32, now: u64) {
        let current = self.eligibility_at(edge, now);
        self.eligibility[edge] = current + increment;
    }

    /// Apply one bounded weight change with clipping and drift accounting.
    fn change_weight(&mut self, edge: usize, delta: f32) {
        let mut weight = self.edge_weight[edge] + delta;
        if weight > self.config.weight_max {
            weight = self.config.weight_max;
        }
        if weight < self.config.weight_min {
            weight = self.config.weight_min;
        }
        let applied = weight - self.edge_weight[edge];
        if applied != 0.0 {
            self.weight_drift_abs_sum += (applied as f64).abs();
            self.weight_updates_total += 1;
            self.weight_updates_this_tick += 1;
        }
        self.edge_weight[edge] = weight;
    }

    /// Gate eligible synapses with a third-factor signal in [-1, 1].  The
    /// caller (Phase 5 runtime) derives it from visible outcomes such as
    /// prediction error or need change — never from evaluator labels.  Each
    /// gate consumes the eligibility it applies.
    pub fn apply_modulation(&mut self, signal: f32) -> (u64, f64) {
        let signal = signal.clamp(-1.0, 1.0);
        if !self.config.plasticity_mode.eligibility_enabled() || signal == 0.0 {
            return (0, 0.0);
        }
        let now = self.microstep;
        let learning_rate = self.config.learning_rate;
        let updates_before = self.weight_updates_total;
        let drift_before = self.weight_drift_abs_sum;
        for edge in 0..self.edge_weight.len() {
            let eligibility = self.eligibility_at(edge, now);
            if eligibility == 0.0 {
                continue;
            }
            self.change_weight(edge, learning_rate * signal * eligibility);
            // Consume: one gating event pays each eligibility once.
            self.eligibility[edge] = 0.0;
        }
        if self.config.projection_competition {
            self.compete_projection(1.0);
        }
        #[cfg(debug_assertions)]
        {
            let ranges_dbg = population_ranges_from(&self.config, self.num_neurons);
            for edge in 0..self.edge_weight.len() {
                let target = self.edge_target[edge] as usize;
                if ranges_dbg.prediction.contains(&target)
                    && self.edge_weight[edge] < 0.0
                {
                    eprintln!(
                        "NEG-EDGE post-compete: edge={edge} source={} target={target} w={:.4}",
                        self.edge_source_of(edge),
                        self.edge_weight[edge]
                    );
                }
            }
        }
        (
            self.weight_updates_total - updates_before,
            self.weight_drift_abs_sum - drift_before,
        )
    }

    /// Competitive normalisation: each S/A source's projection into P sums
    /// to `projection_sum` with a per-edge floor, so no channel's weights
    /// can run to the bounds and no channel can die completely.
    fn compete_projection(&mut self, gate_scale: f32) {
        let ranges = population_ranges_from(&self.config, self.num_neurons);
        let is_source = |neuron: usize| {
            ranges.sensory.contains(&neuron)
                || ranges.action.contains(&neuron)
                || ranges.conjunctive.contains(&neuron)
        };
        let sum = self.config.projection_sum;
        let floor = self.config.projection_floor;
        for source in 0..self.num_neurons {
            if !is_source(source) {
                continue;
            }
            let edges: Vec<usize> = (self.offsets[source] as usize
                ..self.offsets[source + 1] as usize)
                .filter(|edge| {
                    ranges.prediction.contains(&(self.edge_target[*edge] as usize))
                })
                .collect();
            if edges.is_empty() {
                continue;
            }
            // Scale towards `sum`, but every edge stays inside
            // [floor, weight_max]; iterate so the sum converges under the
            // clamps (the old single pass could leave edges far above
            // weight_max when a depressed source was renormalised).
            let max_weight = self.config.weight_max;
            for _ in 0..4 {
                let current: f32 =
                    edges.iter().map(|edge| self.edge_weight[*edge]).sum();
                if current <= 1e-6 {
                    let even = (sum / edges.len() as f32).clamp(floor, max_weight);
                    for edge in &edges {
                        self.edge_weight[*edge] = even;
                    }
                    break;
                }
                for edge in &edges {
                    let scaled = self.edge_weight[*edge] * sum / current;
                    self.edge_weight[*edge] = scaled.clamp(floor, max_weight);
                }
                let after: f32 =
                    edges.iter().map(|edge| self.edge_weight[*edge]).sum();
                if (after - sum).abs() < 0.05 * sum {
                    break;
                }
            }
            // Channel-group cap: one group's share of the source total is
            // bounded; the excess returns to the other groups.  This bounds
            // winner-take-all and with it the softmax's peak confidence.
            let per_channel = self.config.prediction_neurons_per_channel;
            let cap = self.config.projection_cap * sum;
            for channel in 0..3 {
                let group: Vec<usize> = edges
                    .iter()
                    .copied()
                    .filter(|edge| {
                        (self.edge_target[*edge] as usize - ranges.prediction.start)
                            / per_channel
                            == channel
                    })
                    .collect();
                let group_sum: f32 =
                    group.iter().map(|edge| self.edge_weight[*edge]).sum();
                if group_sum > cap && group_sum > 1e-6 {
                    let excess = group_sum - cap;
                    for edge in &group {
                        self.edge_weight[*edge] =
                            (self.edge_weight[*edge] * cap / group_sum)
                                .clamp(floor, self.config.weight_max);
                    }
                    let others: Vec<usize> = edges
                        .iter()
                        .copied()
                        .filter(|edge| !group.contains(edge))
                        .collect();
                    let other_sum: f32 =
                        others.iter().map(|edge| self.edge_weight[*edge]).sum();
                    if other_sum > 1e-6 {
                        for edge in &others {
                            self.edge_weight[*edge] = (self.edge_weight[*edge]
                                + excess * self.edge_weight[*edge] / other_sum)
                                .clamp(floor, self.config.weight_max);
                        }
                    }
                }
            }
            // Uniform-reply blend: pull every edge a step kappa towards the
            // uniform share.  The equilibrium learned contrast is set by the
            // balance between gate increments and kappa — a tunable fixed
            // point instead of a structural one.
            let kappa = self.config.projection_uniform_reply * gate_scale;
            if kappa > 0.0 {
                let uniform = sum / edges.len() as f32;
                for edge in &edges {
                    self.edge_weight[*edge] =
                        (1.0 - kappa) * self.edge_weight[*edge] + kappa * uniform;
                    if self.edge_weight[*edge] < floor {
                        self.edge_weight[*edge] = floor;
                    }
                    if self.edge_weight[*edge] > self.config.weight_max {
                        self.edge_weight[*edge] = self.config.weight_max;
                    }
                }
            }
        }
    }

    /// Single-factor homeostasis: nudge per-neuron thresholds towards the
    /// target activity.  One mechanism, one factor, ablatable by config.
    fn apply_homeostasis(&mut self) {
        let config = self.config.clone();
        let lower = config.threshold_base * 0.5;
        let upper = config.threshold_base * 2.0;
        for neuron in 0..self.num_neurons {
            let error = self.rate_trace[neuron] - config.activity_target;
            let mut base = self.threshold_base[neuron] + config.homeostasis_alpha * error;
            if base < lower {
                base = lower;
            }
            if base > upper {
                base = upper;
            }
            self.threshold_base[neuron] = base;
        }
    }

    /// Validate invariants: finiteness and weight bounds.
    pub fn validate_stability(&self) -> Result<()> {
        for (neuron, membrane) in self.membrane.iter().enumerate() {
            if !membrane.is_finite() {
                return Err(OvisError::Protocol(format!(
                    "membrane of neuron {neuron} is not finite"
                )));
            }
        }
        for weight in &self.edge_weight {
            if !weight.is_finite()
                || *weight < self.config.weight_min
                || *weight > self.config.weight_max
            {
                return Err(OvisError::Protocol(format!(
                    "weight {weight} outside [{}, {}]",
                    self.config.weight_min, self.config.weight_max
                )));
            }
        }
        for (edge, eligibility) in self.eligibility.iter().enumerate() {
            if !eligibility.is_finite() {
                return Err(OvisError::Protocol(format!(
                    "eligibility of edge {edge} is not finite"
                )));
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> BrainSnapshot {
        BrainSnapshot {
            schema: BRAIN_SNAPSHOT_SCHEMA,
            microstep: self.microstep,
            membrane: self.membrane.clone(),
            adaptation: self.adaptation.clone(),
            threshold_base: self.threshold_base.clone(),
            refractory_until: self.refractory_until.clone(),
            rate_trace: self.rate_trace.clone(),
            membrane_trace: self.membrane_trace.clone(),
            drive_trace: self.drive_trace.clone(),
            pre_trace: self.pre_trace.clone(),
            post_trace: self.post_trace.clone(),
            spikes_total: self.spikes_total.clone(),
            input_current: self.input_current.clone(),
            last_spikes: self.last_spikes.clone(),
            offsets: self.offsets.clone(),
            edge_target: self.edge_target.clone(),
            edge_weight: self.edge_weight.clone(),
            in_offsets: self.in_offsets.clone(),
            in_edges: self.in_edges.clone(),
            eligibility: self.eligibility.clone(),
            eligibility_ts: self.eligibility_ts.clone(),
            rng: self.rng.state(),
        }
    }

    pub fn restore(snapshot: BrainSnapshot, config: BrainConfig) -> Result<Self> {
        config.validate()?;
        let num_neurons = config.num_neurons;
        if snapshot.membrane.len() != num_neurons
            || snapshot.offsets.len() != num_neurons + 1
            || snapshot.edge_target.len() != snapshot.edge_weight.len()
            || snapshot.eligibility.len() != snapshot.edge_weight.len()
        {
            return Err(OvisError::Config(
                "brain snapshot dimensions do not match config".into(),
            ));
        }
        if *snapshot.offsets.last().unwrap_or(&0) as usize != snapshot.edge_target.len() {
            return Err(OvisError::Config("brain snapshot CSR is inconsistent".into()));
        }
        let num_excitatory = (config.excitatory_ratio * num_neurons as f64).round() as usize;
        Ok(Network {
            config,
            num_neurons,
            num_excitatory,
            offsets: snapshot.offsets,
            edge_target: snapshot.edge_target,
            edge_weight: snapshot.edge_weight,
            in_offsets: snapshot.in_offsets,
            in_edges: snapshot.in_edges,
            membrane: snapshot.membrane,
            adaptation: snapshot.adaptation,
            threshold_base: snapshot.threshold_base,
            refractory_until: snapshot.refractory_until,
            rate_trace: snapshot.rate_trace,
            membrane_trace: snapshot.membrane_trace,
            drive_trace: snapshot.drive_trace,
            pre_trace: snapshot.pre_trace,
            post_trace: snapshot.post_trace,
            spikes_total: snapshot.spikes_total,
            input_current: snapshot.input_current,
            last_spikes: snapshot.last_spikes,
            tick_input: Vec::new(),
            microstep: snapshot.microstep,
            rng: Rng::from_state(snapshot.rng),
            edge_traversals_total: 0,
            plastic_touches_total: 0,
            plastic_skips_total: 0,
            weight_updates_total: 0,
            weight_drift_abs_sum: 0.0,
            spikes_this_tick: 0,
            excitatory_spikes_this_tick: 0,
            inhibitory_spikes_this_tick: 0,
            edge_traversals_this_tick: 0,
            plastic_touches_this_tick: 0,
            plastic_skips_this_tick: 0,
            weight_updates_this_tick: 0,
            eligibility: snapshot.eligibility,
            eligibility_ts: snapshot.eligibility_ts,
        })
    }

    /// Deterministic content hash over structure and state.
    pub fn fingerprint(&self) -> Result<String> {
        let canonical = self.snapshot().to_value().to_json()?;
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(ovis_core::sha256::to_hex(&hasher.finalize()))
    }
}

fn population_ranges_from(config: &BrainConfig, num_neurons: usize) -> PopulationRanges {
    let sensory_end = config.num_signals;
    let action_end = sensory_end + config.num_actions;
    let prediction_end = action_end + 3 * config.prediction_neurons_per_channel;
    let error_plus_end = prediction_end + 3;
    let error_minus_end = error_plus_end + 3;
    let conjunctive_end = if config.conjunctive_inputs {
        error_minus_end + config.num_signals * (config.num_actions + 1)
    } else {
        error_minus_end
    };
    PopulationRanges {
        sensory: 0..sensory_end,
        action: sensory_end..action_end,
        prediction: action_end..prediction_end,
        error_plus: prediction_end..error_plus_end,
        error_minus: error_plus_end..error_minus_end,
        conjunctive: error_minus_end..conjunctive_end,
        hidden: conjunctive_end..num_neurons,
    }
}

fn build_in_index(
    num_neurons: usize,
    offsets: &[u32],
    edge_target: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut in_offsets = vec![0u32; num_neurons + 1];
    for target in edge_target {
        in_offsets[*target as usize + 1] += 1;
    }
    for neuron in 0..num_neurons {
        in_offsets[neuron + 1] += in_offsets[neuron];
    }
    let mut cursor = in_offsets.clone();
    let mut in_edges = vec![0u32; edge_target.len()];
    for source in 0..num_neurons {
        for edge in offsets[source] as usize..offsets[source + 1] as usize {
            let target = edge_target[edge] as usize;
            in_edges[cursor[target] as usize] = edge as u32;
            cursor[target] += 1;
        }
    }
    (in_offsets, in_edges)
}

fn brain_seed(world_seed: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"ovis-v3-brain-v1");
    hasher.update(&world_seed.to_le_bytes());
    let digest = hasher.finalize();
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Isolated small config for single-neuron dynamics: no synapses.
    fn isolated_config() -> BrainConfig {
        BrainConfig {
            num_neurons: 2,
            connection_probability: 0.0,
            ..Default::default()
        }
    }

    fn input_for(config: &BrainConfig, neuron: usize, current: f32) -> Vec<f32> {
        let mut currents = vec![0.0; config.num_neurons];
        currents[neuron] = current;
        currents
    }

    #[test]
    fn membrane_leaks_to_zero_without_input() {
        let mut network = Network::new(isolated_config(), 1).unwrap();
        network.push_input(&input_for(network.config(), 0, 0.5)).unwrap();
        network.microstep();
        let first = network.membrane(0);
        assert!((first - 0.5).abs() < 1e-6);
        for _ in 0..200 {
            network.microstep();
        }
        assert!(network.membrane(0) > 0.0);
        assert!(network.membrane(0) < first, "membrane must decay");
        assert_eq!(network.spikes_total_of(0), 0);
    }

    #[test]
    fn superthreshold_input_spikes_and_resets() {
        let mut network = Network::new(isolated_config(), 2).unwrap();
        for _ in 0..10 {
            network.push_input(&input_for(network.config(), 0, 1.5)).unwrap();
            network.microstep();
        }
        assert!(network.spikes_total_of(0) > 0, "must fire");
        assert!(network.rate_trace(0) > 0.0);
    }

    #[test]
    fn subthreshold_input_never_spikes() {
        let mut network = Network::new(isolated_config(), 3).unwrap();
        for _ in 0..100 {
            network.push_input(&input_for(network.config(), 0, 0.05)).unwrap();
            network.microstep();
        }
        assert_eq!(network.spikes_total_of(0), 0);
    }

    #[test]
    fn refractory_caps_the_rate() {
        let config = BrainConfig {
            num_neurons: 2,
            connection_probability: 0.0,
            refractory_microsteps: 5,
            ..Default::default()
        };
        let mut network = Network::new(config, 4).unwrap();
        let steps = 600u64;
        for _ in 0..steps {
            network.push_input(&input_for(network.config(), 0, 5.0)).unwrap();
            network.microstep();
        }
        let rate = network.spikes_total_of(0) as f64 / steps as f64;
        let bound = 1.0 / (1.0 + 5.0);
        assert!(rate <= bound + 1e-9, "rate {rate} exceeds refractory bound {bound}");
        assert!(rate > 0.0);
    }

    #[test]
    fn threshold_adaptation_slows_firing() {
        let with_adaptation = BrainConfig {
            num_neurons: 2,
            connection_probability: 0.0,
            adaptation_increment: 0.4,
            ..Default::default()
        };
        let without_adaptation = BrainConfig {
            num_neurons: 2,
            connection_probability: 0.0,
            adaptation_increment: 0.0,
            ..Default::default()
        };
        let run = |config: BrainConfig| -> u64 {
            let mut network = Network::new(config, 5).unwrap();
            for _ in 0..500 {
                network.push_input(&input_for(network.config(), 0, 0.35)).unwrap();
                network.microstep();
            }
            network.spikes_total_of(0)
        };
        assert!(run(with_adaptation) < run(without_adaptation));
    }

    #[test]
    fn zero_input_network_is_silent_and_stable() {
        let config = BrainConfig::default();
        let mut network = Network::new(config, 6).unwrap();
        let zeros = vec![0.0; network.num_neurons()];
        for _ in 0..250 {
            network.push_input(&zeros).unwrap();
            let activity = network.world_tick();
            assert_eq!(activity.spikes, 0, "no input must not fire the network");
        }
        network.validate_stability().unwrap();
    }

    #[test]
    fn random_input_stays_bounded_and_finite() {
        let mut network = Network::new(BrainConfig::default(), 7).unwrap();
        let mut rng = Rng::seed_from_u64(99);
        let mut total_spikes = 0u64;
        let mut total_microsteps = 0u64;
        for _ in 0..250 {
            let currents: Vec<f32> = (0..network.num_neurons())
                .map(|_| if rng.next_f64() < 0.1 { 1.5 } else { 0.0 })
                .collect();
            network.push_input(&currents).unwrap();
            let activity = network.world_tick();
            total_spikes += activity.spikes;
            total_microsteps += activity.microsteps as u64;
        }
        network.validate_stability().unwrap();
        let mean_rate =
            total_spikes as f64 / (total_microsteps as f64 * network.num_neurons() as f64);
        assert!(mean_rate < 0.2, "mean rate {mean_rate} is runaway");
        assert!(network.mean_rate_trace().is_finite());
    }

    #[test]
    fn fixed_seed_reproduces_everything() {
        let build = |seed: u64| -> Network {
            let mut network = Network::new(BrainConfig::default(), seed).unwrap();
            let mut rng = Rng::seed_from_u64(seed);
            for _ in 0..100 {
                let currents: Vec<f32> = (0..network.num_neurons())
                    .map(|_| if rng.next_f64() < 0.1 { 1.5 } else { 0.0 })
                    .collect();
                network.push_input(&currents).unwrap();
                network.world_tick();
            }
            network
        };
        let a = build(21);
        let b = build(21);
        assert_eq!(a.fingerprint().unwrap(), b.fingerprint().unwrap());
        let c = build(22);
        assert_ne!(a.fingerprint().unwrap(), c.fingerprint().unwrap());
    }

    #[test]
    fn snapshot_roundtrip_preserves_trajectory() {
        let config = BrainConfig {
            plasticity_mode: PlasticityMode::StdpOnly,
            ..Default::default()
        };
        let mut a = Network::new(config.clone(), 8).unwrap();
        let num_neurons = a.num_neurons();
        let mut rng = Rng::seed_from_u64(8);
        let mut drive = || -> Vec<f32> {
            (0..num_neurons)
                .map(|_| if rng.next_f64() < 0.15 { 1.4 } else { 0.0 })
                .collect()
        };
        for _ in 0..20 {
            let currents = drive();
            a.push_input(&currents).unwrap();
            a.world_tick();
        }
        let snapshot = BrainSnapshot::from_value(&a.snapshot().to_value()).unwrap();
        let mut b = Network::restore(snapshot, config).unwrap();
        for _ in 0..30 {
            let currents = drive();
            let currents2 = currents.clone();
            a.push_input(&currents).unwrap();
            b.push_input(&currents2).unwrap();
            let activity_a = a.world_tick();
            let activity_b = b.world_tick();
            assert_eq!(activity_a.spikes, activity_b.spikes);
        }
        assert_eq!(a.fingerprint().unwrap(), b.fingerprint().unwrap());
    }

    #[test]
    fn connectivity_respects_bounds_and_ratio() {
        let config = BrainConfig::default();
        let network = Network::new(config.clone(), 9).unwrap();
        let expected = (network.num_neurons() as f64
            * (network.num_neurons() - 1) as f64
            * config.connection_probability) as i64;
        let actual = network.num_synapses() as i64;
        assert!(
            (actual - expected).abs() < (expected as f64 * 0.2) as i64,
            "synapse count {actual} far from expectation {expected}"
        );
        for source in 0..network.num_neurons() {
            for (_target, weight) in network.out_edges(source) {
                if network.is_excitatory(source) {
                    assert!(weight > 0.0);
                } else {
                    assert!(weight < 0.0);
                }
                assert!(weight >= config.weight_min && weight <= config.weight_max);
            }
        }
        assert_eq!(*network.offsets.last().unwrap() as usize, network.num_synapses());
        assert!(network.offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        // In-index covers exactly the same edge set.
        assert_eq!(network.in_edges.len(), network.num_synapses());
        let mut seen = vec![false; network.num_synapses()];
        for target in 0..network.num_neurons {
            for slot in
                network.in_offsets[target] as usize..network.in_offsets[target + 1] as usize
            {
                let edge = network.in_edges[slot] as usize;
                assert!(!seen[edge], "edge listed twice in the in-index");
                seen[edge] = true;
                assert_eq!(network.edge_target[edge] as usize, target);
            }
        }
        assert!(seen.iter().all(|flag| *flag));
    }

    #[test]
    fn tick_activity_reports_costs() {
        let mut network = Network::new(BrainConfig::default(), 10).unwrap();
        let currents = vec![1.6; network.num_neurons()];
        network.push_input(&currents).unwrap();
        let activity = network.world_tick();
        assert_eq!(activity.microsteps, 4);
        assert!(activity.edge_traversals > 0);
        assert_eq!(
            activity.spikes,
            activity.excitatory_spikes + activity.inhibitory_spikes
        );
        let zeros = vec![0.0; network.num_neurons()];
        network.push_input(&zeros).unwrap();
        let idle = network.world_tick();
        assert!(idle.spikes < activity.spikes || idle.spikes == 0);
        assert!(idle.edge_traversals <= activity.edge_traversals || idle.spikes > 0);
    }

    // ---- Phase 4 plasticity tests ----

    /// Small chain A(0) -> B(1) plus an unrelated edge C(2) -> D(3), built
    /// by hand so the correlated and idle synapses are known exactly.
    /// A(0) drives B(1) through two 0.5 synapses; C(2) -> D(3) is an idle
    /// control edge.  Pulses arrive every 25 microsteps: B reliably fires
    /// one microstep after each A spike, so causal (pre-before-post) pairing
    /// dominates, and a one-microstep pulse leaves no residual membrane
    /// charge behind after the spike.
    fn chain_network(mode: PlasticityMode) -> (Network, usize, usize) {
        let config = BrainConfig {
            num_neurons: 4,
            connection_probability: 0.0,
            plasticity_mode: mode,
            learning_rate: 0.05,
            threshold_base: 0.9,
            ..Default::default()
        };
        let mut network = Network::new(config, 42).unwrap();
        network.force_edge(0, 1, 0.5);
        let first = network.num_synapses() - 1;
        network.force_edge(0, 1, 0.5);
        let second = network.num_synapses() - 1;
        network.force_edge(2, 3, 0.4);
        let cd = network.num_synapses() - 1;
        (network, first.min(second), cd)
    }

    /// Deliver `pulses` single-microstep pulses to A, `gap` microsteps
    /// apart, advancing the network the whole time.
    fn pulse_chain(network: &mut Network, pulses: usize, gap: usize) {
        for _ in 0..pulses {
            let mut currents = vec![0.0; network.num_neurons()];
            currents[0] = 1.6;
            network.push_input(&currents).unwrap();
            network.microstep();
            for _ in 1..gap {
                network.microstep();
            }
        }
    }

    #[test]
    fn plasticity_off_leaves_weights_unchanged() {
        let (mut network, ab, cd) = chain_network(PlasticityMode::Off);
        let before_ab = network.weight_of_edge(ab);
        let before_cd = network.weight_of_edge(cd);
        pulse_chain(&mut network, 8, 25);
        assert!(network.spikes_total_of(1) > 0, "chain must fire");
        assert_eq!(network.weight_of_edge(ab), before_ab);
        assert_eq!(network.weight_of_edge(cd), before_cd);
        let (_, _, updates, _) = network.plasticity_stats();
        assert_eq!(updates, 0);
    }

    #[test]
    fn stdp_potentiates_correlated_and_ignores_idle() {
        let (mut network, ab, cd) = chain_network(PlasticityMode::StdpOnly);
        let before_ab = network.weight_of_edge(ab);
        let before_cd = network.weight_of_edge(cd);
        pulse_chain(&mut network, 8, 25);
        assert!(network.spikes_total_of(1) > 0, "chain must fire");
        assert!(
            network.weight_of_edge(ab) > before_ab,
            "correlated input must potentiate ({} -> {})",
            before_ab,
            network.weight_of_edge(ab)
        );
        assert_eq!(network.weight_of_edge(cd), before_cd, "idle synapse must not change");
        network.validate_stability().unwrap();
    }

    #[test]
    fn gated_mode_requires_modulation_signal() {
        let (mut network, ab, _cd) = chain_network(PlasticityMode::ModulatedTrace);
        let before = network.weight_of_edge(ab);
        pulse_chain(&mut network, 8, 25);
        assert_eq!(
            network.weight_of_edge(ab), before,
            "without a gate the weights must not move"
        );
        let (updates, drift) = network.apply_modulation(1.0);
        assert!(updates > 0, "gating must apply accumulated eligibility");
        assert!(drift > 0.0);
        assert!(network.weight_of_edge(ab) > before);
        let (updates_again, _) = network.apply_modulation(1.0);
        assert_eq!(updates_again, 0, "eligibility is consumed per gate");
        network.validate_stability().unwrap();
    }

    #[test]
    fn eligibility_decays_lazily_as_configured() {
        let (mut network, ab, _cd) = chain_network(PlasticityMode::ModulatedTrace);
        pulse_chain(&mut network, 5, 25);
        // Flush: one-microstep pulses leave no residual charge, so the
        // network is silent from here on.
        for _ in 0..5 {
            network.microstep();
        }
        let eligibility_now = network.eligibility_at(ab, network.microstep_count());
        assert!(eligibility_now.abs() > 1e-6, "pairings must leave eligibility");
        for _ in 0..10 {
            network.microstep();
        }
        let eligibility_later = network.eligibility_at(ab, network.microstep_count());
        let expected = eligibility_now * 0.95f32.powi(10);
        assert!(
            (eligibility_later - expected).abs() < 1e-6,
            "decay {eligibility_later} != expected {expected}"
        );
    }

    #[test]
    fn weights_stay_bounded_under_aggressive_stdp() {
        let config = BrainConfig {
            plasticity_mode: PlasticityMode::StdpOnly,
            learning_rate: 0.1,
            ..Default::default()
        };
        let mut network = Network::new(config, 77).unwrap();
        let mut rng = Rng::seed_from_u64(77);
        for _ in 0..500 {
            let currents: Vec<f32> = (0..network.num_neurons())
                .map(|_| if rng.next_f64() < 0.4 { 1.6 } else { 0.0 })
                .collect();
            network.push_input(&currents).unwrap();
            network.world_tick();
        }
        network.validate_stability().unwrap();
        let (_, _, updates, _) = network.plasticity_stats();
        assert!(updates > 0, "aggressive drive must produce updates");
    }

    #[test]
    fn plasticity_budget_caps_edge_touches() {
        let config = BrainConfig {
            plasticity_mode: PlasticityMode::StdpOnly,
            plasticity_edge_budget_per_microstep: 5,
            ..Default::default()
        };
        let mut network = Network::new(config, 78).unwrap();
        let mut rng = Rng::seed_from_u64(78);
        let mut touches = 0u64;
        let mut skips = 0u64;
        for _ in 0..50 {
            let currents: Vec<f32> = (0..network.num_neurons())
                .map(|_| if rng.next_f64() < 0.4 { 1.6 } else { 0.0 })
                .collect();
            network.push_input(&currents).unwrap();
            let activity = network.world_tick();
            touches += activity.plastic_touches;
            skips += activity.plastic_skips;
        }
        assert!(touches > 0);
        assert!(skips > 0, "a tiny budget must be exhausted");
        assert!(
            touches <= 5 * network.config().microsteps_per_world_tick as u64 * 50,
            "touches exceeded the budget"
        );
    }

    #[test]
    fn plastic_streams_are_reproducible() {
        let run = |seed: u64| -> (String, Vec<f32>) {
            let config = BrainConfig {
                plasticity_mode: PlasticityMode::StdpOnly,
                learning_rate: 0.02,
                ..Default::default()
            };
            let mut network = Network::new(config, seed).unwrap();
            let mut rng = Rng::seed_from_u64(seed);
            for _ in 0..200 {
                let currents: Vec<f32> = (0..network.num_neurons())
                    .map(|_| if rng.next_f64() < 0.2 { 1.6 } else { 0.0 })
                    .collect();
                network.push_input(&currents).unwrap();
                network.world_tick();
            }
            let weights = (0..network.num_synapses())
                .map(|edge| network.weight_of_edge(edge))
                .collect();
            (network.fingerprint().unwrap(), weights)
        };
        let (fp_a, w_a) = run(31);
        let (fp_b, w_b) = run(31);
        assert_eq!(fp_a, fp_b);
        assert_eq!(w_a, w_b);
        let (fp_c, _) = run(32);
        assert_ne!(fp_a, fp_c);
    }

    #[test]
    fn homeostasis_pulls_activity_towards_target() {
        let run = |enabled: bool| -> (f32, f32) {
            let config = BrainConfig {
                plasticity_mode: PlasticityMode::Off,
                homeostasis_enabled: enabled,
                activity_target: 0.02,
                homeostasis_alpha: 0.2,
                homeostasis_interval_microsteps: 50,
                ..Default::default()
            };
            let mut network = Network::new(config, 79).unwrap();
            let mut rng = Rng::seed_from_u64(79);
            for _ in 0..400 {
                let currents: Vec<f32> = (0..network.num_neurons())
                    .map(|_| if rng.next_f64() < 0.25 { 1.8 } else { 0.0 })
                    .collect();
                network.push_input(&currents).unwrap();
                network.world_tick();
            }
            (network.mean_rate_trace(), network.threshold_base_of(0))
        };
        let (rate_off, base_off) = run(false);
        let (rate_on, base_on) = run(true);
        assert!(
            rate_on < rate_off,
            "homeostasis must reduce over-activity (on {rate_on} vs off {rate_off})"
        );
        assert!(base_on > base_off, "thresholds must have risen");
    }

    #[test]
    fn population_layout_is_contiguous_and_complete() {
        let config = BrainConfig::default();
        let network = Network::new(config, 90).unwrap();
        let ranges = network.population_ranges();
        assert_eq!(ranges.sensory.len(), 4);
        assert_eq!(ranges.action.len(), 3);
        assert_eq!(ranges.prediction.len(), 6);
        assert_eq!(ranges.error_plus.len(), 3);
        assert_eq!(ranges.error_minus.len(), 3);
        assert!(ranges.hidden.len() >= 32);
        assert_eq!(ranges.sensory.start, 0);
        assert_eq!(ranges.action.start, ranges.sensory.end);
        assert_eq!(ranges.prediction.start, ranges.action.end);
        assert_eq!(ranges.error_plus.start, ranges.prediction.end);
        assert_eq!(ranges.error_minus.start, ranges.error_plus.end);
        assert_eq!(ranges.hidden.start, ranges.error_minus.end);
        assert_eq!(ranges.hidden.end, network.num_neurons());
    }

    #[test]
    fn prediction_traces_are_bounded() {
        let mut network = Network::new(BrainConfig::default(), 91).unwrap();
        let ranges = network.population_ranges();
        // Bias current into every P neuron drives them into activity.
        let mut input = vec![0.0; network.num_neurons()];
        for neuron in ranges.prediction.clone() {
            input[neuron] = 1.5;
        }
        for _ in 0..50 {
            network.forward(&input).unwrap();
        }
        let prediction = network.read_prediction_traces();
        assert_eq!(prediction.len(), 3);
        for value in &prediction {
            assert!((0.0..=1.0).contains(value), "trace {value} out of range");
        }
        assert!(prediction.iter().any(|value| *value > 0.0));
    }

    #[test]
    fn probe_leaves_state_and_learning_untouched() {
        let config = BrainConfig {
            plasticity_mode: PlasticityMode::PredictiveError,
            ..Default::default()
        };
        let mut network = Network::new(config, 92).unwrap();
        let ranges = network.population_ranges();
        let mut input = vec![0.0; network.num_neurons()];
        input[0] = 1.6; // sensory neuron 0
        for _ in 0..10 {
            network.forward(&input).unwrap();
        }
        let fingerprint_before = network.fingerprint().unwrap();
        let stats_before = network.plasticity_stats();
        let probe_input = {
            let mut vector = vec![0.0; network.num_neurons()];
            vector[0] = 1.6;
            vector[ranges.action.start] = 1.6;
            vector
        };
        for _ in 0..5 {
            let prediction = network.predict_probe(&probe_input, false).unwrap();
            assert_eq!(prediction.len(), 3);
        }
        assert_eq!(
            network.fingerprint().unwrap(),
            fingerprint_before,
            "probe must not change any state"
        );
        assert_eq!(network.plasticity_stats(), stats_before);
    }

    #[test]
    fn per_target_gate_updates_only_gated_targets() {
        let config = BrainConfig {
            num_neurons: 64,
            connection_probability: 0.1,
            plasticity_mode: PlasticityMode::PredictiveError,
            ..Default::default()
        };
        let mut network = Network::new(config, 93).unwrap();
        // Drive activity so pairing eligibility accumulates.
        let mut rng = Rng::seed_from_u64(93);
        let mut input: Vec<f32> = (0..network.num_neurons())
            .map(|_| if rng.next_f64() < 0.3 { 1.5 } else { 0.0 })
            .collect();
        for _ in 0..20 {
            network.forward(&input).unwrap();
            input = (0..network.num_neurons())
                .map(|_| if rng.next_f64() < 0.3 { 1.5 } else { 0.0 })
                .collect();
        }
        let ranges = network.population_ranges();
        // Gate only the P population, zero elsewhere.
        let mut gates = vec![0.0f32; network.num_neurons()];
        for neuron in ranges.prediction.clone() {
            gates[neuron] = 1.0;
        }
        let weights_before: Vec<f32> = (0..network.num_synapses())
            .map(|edge| network.weight_of_edge(edge))
            .collect();
        let (updates, drift) = network.apply_modulation_per_target(&gates);
        assert!(updates > 0 || drift == 0.0);
        for edge in 0..network.num_synapses() {
            let target = network.edge_target_of(edge) as usize;
            if !ranges.prediction.contains(&target) {
                assert_eq!(
                    network.weight_of_edge(edge),
                    weights_before[edge],
                    "edge into non-gated target {target} must not change"
                );
            }
        }
    }

    #[test]
    fn snapshot_schema_is_enforced() {
        let network = Network::new(BrainConfig::default(), 80).unwrap();
        let text = network
            .snapshot()
            .to_value()
            .to_json()
            .unwrap()
            .replace("\"schema\":4", "\"schema\":1");
        let parsed = ovis_core::json::parse(&text).unwrap();
        assert!(BrainSnapshot::from_value(&parsed).is_err());
    }
}
