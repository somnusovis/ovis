use ovis_core::json::Value;
use ovis_core::{OvisError, Result};

/// Plasticity regime selector, mirroring the execution plan's requirement
/// that comparisons stay fair and ablatable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlasticityMode {
    #[default]
    Off,
    /// Direct pairwise STDP weight updates on spikes.
    StdpOnly,
    /// Eligibility accumulates locally; weights change only when gated.
    /// Same kernel mechanics as `ModulatedTrace`; the two names differ in
    /// what the runtime will feed as the gate signal (prediction error vs
    /// reward/need change), which is wired in Phase 5.
    PredictiveError,
    ModulatedTrace,
}

impl PlasticityMode {
    pub fn name(self) -> &'static str {
        match self {
            PlasticityMode::Off => "off",
            PlasticityMode::StdpOnly => "stdp_only",
            PlasticityMode::PredictiveError => "predictive_error",
            PlasticityMode::ModulatedTrace => "modulated_trace",
        }
    }

    pub fn from_name(text: &str) -> Result<Self> {
        match text {
            "off" => Ok(PlasticityMode::Off),
            "stdp_only" => Ok(PlasticityMode::StdpOnly),
            "predictive_error" => Ok(PlasticityMode::PredictiveError),
            "modulated_trace" => Ok(PlasticityMode::ModulatedTrace),
            other => Err(OvisError::Config(format!(
                "unknown plasticity_mode {other}"
            ))),
        }
    }

    pub fn eligibility_enabled(self) -> bool {
        matches!(
            self,
            PlasticityMode::PredictiveError | PlasticityMode::ModulatedTrace
        )
    }

    pub fn direct_stdp(self) -> bool {
        self == PlasticityMode::StdpOnly
    }
}

/// Kernel hyper-parameters.  These are engineering starting points from the
/// execution plan (§6), not biological truth.
#[derive(Debug, Clone, PartialEq)]
pub struct BrainConfig {
    /// Development scale: 256 or 512 neurons.
    pub num_neurons: usize,
    /// Fraction of excitatory neurons; the rest are inhibitory.
    pub excitatory_ratio: f64,
    /// Probability that an ordered pair (i != j) is connected.
    pub connection_probability: f64,
    /// Neural microsteps executed per world tick.
    pub microsteps_per_world_tick: u32,
    /// Hard weight bounds.
    pub weight_min: f32,
    pub weight_max: f32,
    /// Initial weight magnitude range (sign from the source population).
    pub weight_init_min: f32,
    pub weight_init_max: f32,
    /// Membrane leak per microstep; 0.90 ~ tau 9.5 ms.
    pub membrane_decay: f32,
    /// Nominal base spike threshold (per-neuron copies live in the network
    /// because homeostasis adjusts them).
    pub threshold_base: f32,
    /// Threshold adaptation added on each spike; decays by
    /// `adaptation_decay`.
    pub adaptation_increment: f32,
    /// 0.95 ~ tau 19.5 ms.
    pub adaptation_decay: f32,
    /// Absolute refractory period in microsteps.
    pub refractory_microsteps: u32,
    /// Spike-rate trace decay; 0.98 ~ tau 49 ms.
    pub trace_decay: f32,
    /// Reset potential after a spike.
    pub reset_potential: f32,
    /// Multiplier applied to external input currents.
    pub input_scale: f32,
    /// Hard cap on synapse count.
    pub max_synapses: usize,
    // ---- Phase 4: local plasticity ----
    pub plasticity_mode: PlasticityMode,
    /// Overall learning rate for every weight change.
    pub learning_rate: f32,
    /// Per-microstep decay of synaptic eligibility traces.
    pub eligibility_decay: f32,
    /// Decay of the pre/post spike traces used for STDP pairing.
    pub stdp_trace_decay: f32,
    /// LTP amplitude (pre-before-post, applied to the pre-trace).
    pub stdp_a_plus: f32,
    /// LTD amplitude (post-before-pre, applied to the post-trace).
    pub stdp_a_minus: f32,
    /// Hard cap on plastic edge touches per microstep; further touches are
    /// skipped and counted.
    pub plasticity_edge_budget_per_microstep: u64,
    // ---- SNN repair round: structured readout pathway ----
    /// Dense plastic projection S,A -> P as the plan's Phase-5 "predictive
    /// projection" (random sparse connectivity leaves the readout nearly
    /// disconnected from its inputs).
    pub structured_readout_projection: bool,
    /// Conjunctive input population: one neuron per (signal, action) pair
    /// (rest included as the last action index).  The additive drive
    /// readout cannot represent signal-action interactions; conjunctive
    /// basis expansion restores full expressiveness for the projection.
    pub conjunctive_inputs: bool,
    /// After each error gate, rescale every S/A source's projection weights
    /// into P to a fixed sum (competitive normalisation; prevents runaway
    /// winner-take-all saturation and keeps all channels eligible).
    pub projection_competition: bool,
    /// Target sum per source for the competition; per-edge floor keeps
    /// depressed channels spiking so their eligibility survives.
    pub projection_sum: f32,
    pub projection_floor: f32,
    /// Cap on one channel group's share of a source's projection total
    /// (winner-take-all bound): excess is redistributed to the other
    /// groups, bounding the softmax's maximum confidence.
    pub projection_cap: f32,
    /// Blend each source's projection towards uniform shares after every
    /// gate: w = (1-κ)·scaled + κ·uniform.  Fights rich-get-richer drift
    /// while preserving learned differences at the κ-vs-gate equilibrium.
    pub projection_uniform_reply: f32,
    /// Scale spike-adaptation for P neurons only: strong adaptation pins
    /// their firing rate and mutes the rate code (1.0 = unchanged).
    pub prediction_adaptation_scale: f32,

    // ---- Phase 5: functional populations ----
    /// Sensory population size; must match the world's signal channel count.
    pub num_signals: usize,
    /// Action-coding population size; must match the world's action slots.
    pub num_actions: usize,
    /// Prediction neurons per reward channel (averaged for readout).
    pub prediction_neurons_per_channel: usize,
    /// Constant bias current into prediction neurons so their traces carry
    /// a readable baseline even before learning shapes them.
    pub prediction_bias: f32,

    // ---- Phase 4B: single-factor homeostasis (ablatable) ----
    pub homeostasis_enabled: bool,
    /// Target per-microstep spike probability the threshold adapts towards.
    pub activity_target: f32,
    /// Threshold adjustment rate towards the activity target.
    pub homeostasis_alpha: f32,
    /// Homeostasis acts every this many microsteps.
    pub homeostasis_interval_microsteps: u32,
}

impl Default for BrainConfig {
    fn default() -> Self {
        BrainConfig {
            num_neurons: 256,
            excitatory_ratio: 0.80,
            connection_probability: 0.02,
            microsteps_per_world_tick: 4,
            weight_min: -1.0,
            weight_max: 1.0,
            weight_init_min: 0.05,
            weight_init_max: 0.5,
            membrane_decay: 0.90,
            threshold_base: 1.0,
            adaptation_increment: 0.2,
            adaptation_decay: 0.95,
            refractory_microsteps: 2,
            trace_decay: 0.98,
            reset_potential: 0.0,
            input_scale: 1.0,
            max_synapses: 20_000,
            plasticity_mode: PlasticityMode::Off,
            learning_rate: 0.001,
            eligibility_decay: 0.95,
            stdp_trace_decay: 0.90,
            stdp_a_plus: 1.0,
            stdp_a_minus: 1.0,
            plasticity_edge_budget_per_microstep: 10_000,
            structured_readout_projection: false,
            conjunctive_inputs: false,
            projection_competition: false,
            projection_sum: 1.2,
            projection_floor: 0.05,
            projection_cap: 0.72,
            projection_uniform_reply: 0.0,
            prediction_adaptation_scale: 1.0,
            num_signals: 4,
            num_actions: 3,
            prediction_neurons_per_channel: 2,
            prediction_bias: 0.18,
            homeostasis_enabled: false,
            activity_target: 0.05,
            homeostasis_alpha: 0.05,
            homeostasis_interval_microsteps: 100,
        }
    }
}

impl BrainConfig {
    /// Sensory + action + prediction + error (+ conjunctive) populations.
    pub fn reserved_neurons(&self) -> usize {
        let base = self.num_signals
            + self.num_actions
            + 3 * self.prediction_neurons_per_channel
            + 6;
        if self.conjunctive_inputs {
            base + self.num_signals * (self.num_actions + 1)
        } else {
            base
        }
    }

    /// Stricter check for networks used through the population interface
    /// (S/A/P/E+/E-/H layout must fit with a real hidden pool).
    pub fn validate_for_populations(&self) -> Result<()> {
        self.validate()?;
        let reserved = self.reserved_neurons();
        if self.num_neurons < reserved + 32 {
            return Err(OvisError::Config(format!(
                "num_neurons {} must leave >= 32 hidden neurons after {reserved} population neurons",
                self.num_neurons
            )));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_neurons < 2 || self.num_neurons > 4096 {
            return Err(OvisError::Config("num_neurons must be in [2, 4096]".into()));
        }
        if !(0.5..=0.95).contains(&self.excitatory_ratio) {
            return Err(OvisError::Config("excitatory_ratio must be in [0.5, 0.95]".into()));
        }
        if !(0.0..=0.2).contains(&self.connection_probability) {
            return Err(OvisError::Config(
                "connection_probability must be in [0.0, 0.2]".into(),
            ));
        }
        if self.microsteps_per_world_tick == 0 || self.microsteps_per_world_tick > 64 {
            return Err(OvisError::Config(
                "microsteps_per_world_tick must be in [1, 64]".into(),
            ));
        }
        if !(self.weight_min < 0.0 && self.weight_max > 0.0) {
            return Err(OvisError::Config("weight bounds must straddle zero".into()));
        }
        if self.weight_init_min <= 0.0 || self.weight_init_max < self.weight_init_min {
            return Err(OvisError::Config(
                "weight_init range must satisfy 0 < min <= max".into(),
            ));
        }
        if self.weight_init_max > self.weight_max || -self.weight_init_max < self.weight_min {
            return Err(OvisError::Config("weight_init range exceeds weight bounds".into()));
        }
        for (name, value) in [
            ("membrane_decay", self.membrane_decay),
            ("adaptation_decay", self.adaptation_decay),
            ("trace_decay", self.trace_decay),
            ("eligibility_decay", self.eligibility_decay),
            ("stdp_trace_decay", self.stdp_trace_decay),
        ] {
            if !(0.0..1.0).contains(&value) || !value.is_finite() {
                return Err(OvisError::Config(format!("{name} must be in [0, 1)")));
            }
        }
        if self.threshold_base <= 0.0 || !self.threshold_base.is_finite() {
            return Err(OvisError::Config("threshold_base must be positive".into()));
        }
        if self.adaptation_increment < 0.0 || !self.adaptation_increment.is_finite() {
            return Err(OvisError::Config("adaptation_increment must be >= 0".into()));
        }
        if !self.reset_potential.is_finite() || !self.input_scale.is_finite() {
            return Err(OvisError::Config("reset_potential/input_scale must be finite".into()));
        }
        if self.max_synapses < 10 {
            return Err(OvisError::Config("max_synapses must be >= 10".into()));
        }
        if !(1e-6..=1.0).contains(&self.learning_rate) || !self.learning_rate.is_finite() {
            return Err(OvisError::Config("learning_rate must be in [1e-6, 1.0]".into()));
        }
        for (name, value) in [
            ("stdp_a_plus", self.stdp_a_plus),
            ("stdp_a_minus", self.stdp_a_minus),
        ] {
            if !(1e-6..=10.0).contains(&value) || !value.is_finite() {
                return Err(OvisError::Config(format!("{name} must be in [1e-6, 10]")));
            }
        }
        if self.plasticity_edge_budget_per_microstep == 0 {
            return Err(OvisError::Config(
                "plasticity_edge_budget_per_microstep must be >= 1".into(),
            ));
        }
        if self.projection_competition
            && (!(0.3..=3.0).contains(&self.projection_sum)
                || !(0.01..=0.3).contains(&self.projection_floor)
                || !(0.34..=0.95).contains(&self.projection_cap)
                || !(0.0..=0.5).contains(&self.projection_uniform_reply))
        {
            return Err(OvisError::Config(
                "projection cap must be in [0.34, 0.95]".into(),
            ));
        }
        if self.projection_competition
            && (!(0.3..=3.0).contains(&self.projection_sum)
                || !(0.01..=0.3).contains(&self.projection_floor))
        {
            return Err(OvisError::Config(
                "projection_sum must be in [0.3, 3.0] and floor in [0.01, 0.3]".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.prediction_adaptation_scale)
            || !self.prediction_adaptation_scale.is_finite()
        {
            return Err(OvisError::Config(
                "prediction_adaptation_scale must be in [0.0, 1.0]".into(),
            ));
        }
        if self.num_signals < 2 || self.num_signals > 64 {
            return Err(OvisError::Config("num_signals must be in [2, 64]".into()));
        }
        if self.num_actions < 2 || self.num_actions > 32 {
            return Err(OvisError::Config("num_actions must be in [2, 32]".into()));
        }
        if self.prediction_neurons_per_channel == 0
            || self.prediction_neurons_per_channel > 8
        {
            return Err(OvisError::Config(
                "prediction_neurons_per_channel must be in [1, 8]".into(),
            ));
        }
        if !self.prediction_bias.is_finite() || !(0.0..=0.5).contains(&self.prediction_bias) {
            return Err(OvisError::Config("prediction_bias must be in [0, 0.5]".into()));
        }
        if !(1e-4..=0.5).contains(&self.activity_target) || !self.activity_target.is_finite() {
            return Err(OvisError::Config("activity_target must be in [1e-4, 0.5]".into()));
        }
        if !(1e-4..=1.0).contains(&self.homeostasis_alpha) || !self.homeostasis_alpha.is_finite() {
            return Err(OvisError::Config("homeostasis_alpha must be in [1e-4, 1]".into()));
        }
        if self.homeostasis_interval_microsteps == 0
            || self.homeostasis_interval_microsteps > 100_000
        {
            return Err(OvisError::Config(
                "homeostasis_interval_microsteps must be in [1, 100000]".into(),
            ));
        }
        Ok(())
    }

    pub fn to_value(&self) -> Value {
        Value::object()
            .set("num_neurons", self.num_neurons)
            .set("excitatory_ratio", self.excitatory_ratio)
            .set("connection_probability", self.connection_probability)
            .set("microsteps_per_world_tick", self.microsteps_per_world_tick)
            .set("weight_min", self.weight_min)
            .set("weight_max", self.weight_max)
            .set("weight_init_min", self.weight_init_min)
            .set("weight_init_max", self.weight_init_max)
            .set("membrane_decay", self.membrane_decay)
            .set("threshold_base", self.threshold_base)
            .set("adaptation_increment", self.adaptation_increment)
            .set("adaptation_decay", self.adaptation_decay)
            .set("refractory_microsteps", self.refractory_microsteps)
            .set("trace_decay", self.trace_decay)
            .set("reset_potential", self.reset_potential)
            .set("input_scale", self.input_scale)
            .set("max_synapses", self.max_synapses)
            .set("plasticity_mode", self.plasticity_mode.name())
            .set("learning_rate", self.learning_rate)
            .set("eligibility_decay", self.eligibility_decay)
            .set("stdp_trace_decay", self.stdp_trace_decay)
            .set("stdp_a_plus", self.stdp_a_plus)
            .set("stdp_a_minus", self.stdp_a_minus)
            .set(
                "plasticity_edge_budget_per_microstep",
                self.plasticity_edge_budget_per_microstep,
            )
            .set("structured_readout_projection", self.structured_readout_projection)
            .set("conjunctive_inputs", self.conjunctive_inputs)
            .set("projection_competition", self.projection_competition)
            .set("projection_sum", self.projection_sum)
            .set("projection_floor", self.projection_floor)
            .set("projection_cap", self.projection_cap)
            .set("projection_uniform_reply", self.projection_uniform_reply)
            .set("prediction_adaptation_scale", self.prediction_adaptation_scale)
            .set("num_signals", self.num_signals)
            .set("num_actions", self.num_actions)
            .set("prediction_neurons_per_channel", self.prediction_neurons_per_channel)
            .set("prediction_bias", self.prediction_bias)
            .set("homeostasis_enabled", self.homeostasis_enabled)
            .set("activity_target", self.activity_target)
            .set("homeostasis_alpha", self.homeostasis_alpha)
            .set(
                "homeostasis_interval_microsteps",
                self.homeostasis_interval_microsteps,
            )
    }

    pub fn from_value(value: &Value) -> Result<BrainConfig> {
        let defaults = BrainConfig::default();
        let number = |key: &str| -> Result<f64> {
            value
                .get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| OvisError::Config(format!("brain.{key} must be a number")))
        };
        // Partial configurations fall back to declared defaults instead of
        // failing, so study documents only need to state what they change.
        let number_or = |key: &str, fallback: f64| -> Result<f64> {
            Ok(value.get(key).and_then(Value::as_f64).unwrap_or(fallback))
        };
        let config = BrainConfig {
            num_neurons: number_or("num_neurons", defaults.num_neurons as f64)? as usize,
            excitatory_ratio: number_or("excitatory_ratio", defaults.excitatory_ratio)?,
            connection_probability: number_or("connection_probability", defaults.connection_probability)?,
            microsteps_per_world_tick: number_or("microsteps_per_world_tick", defaults.microsteps_per_world_tick as f64)? as u32,
            weight_min: number_or("weight_min", defaults.weight_min as f64)? as f32,
            weight_max: number_or("weight_max", defaults.weight_max as f64)? as f32,
            weight_init_min: number_or("weight_init_min", defaults.weight_init_min as f64)? as f32,
            weight_init_max: number_or("weight_init_max", defaults.weight_init_max as f64)? as f32,
            membrane_decay: number_or("membrane_decay", defaults.membrane_decay as f64)? as f32,
            threshold_base: number_or("threshold_base", defaults.threshold_base as f64)? as f32,
            adaptation_increment: number_or("adaptation_increment", defaults.adaptation_increment as f64)? as f32,
            adaptation_decay: number_or("adaptation_decay", defaults.adaptation_decay as f64)? as f32,
            refractory_microsteps: number_or("refractory_microsteps", defaults.refractory_microsteps as f64)? as u32,
            trace_decay: number_or("trace_decay", defaults.trace_decay as f64)? as f32,
            reset_potential: number_or("reset_potential", defaults.reset_potential as f64)? as f32,
            input_scale: number_or("input_scale", defaults.input_scale as f64)? as f32,
            max_synapses: number_or("max_synapses", defaults.max_synapses as f64)? as usize,
            plasticity_mode: match value.get("plasticity_mode").and_then(Value::as_str) {
                Some(text) => PlasticityMode::from_name(text)?,
                None => PlasticityMode::Off,
            },
            learning_rate: number_or("learning_rate", defaults.learning_rate as f64)? as f32,
            eligibility_decay: number_or("eligibility_decay", defaults.eligibility_decay as f64)? as f32,
            stdp_trace_decay: number_or("stdp_trace_decay", defaults.stdp_trace_decay as f64)? as f32,
            stdp_a_plus: number_or("stdp_a_plus", defaults.stdp_a_plus as f64)? as f32,
            stdp_a_minus: number_or("stdp_a_minus", defaults.stdp_a_minus as f64)? as f32,
            plasticity_edge_budget_per_microstep: number_or(
                "plasticity_edge_budget_per_microstep",
                defaults.plasticity_edge_budget_per_microstep as f64,
            )? as u64,
            structured_readout_projection: value
                .get("structured_readout_projection")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            conjunctive_inputs: value
                .get("conjunctive_inputs")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            projection_competition: value
                .get("projection_competition")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            projection_sum: number_or(
                "projection_sum",
                defaults.projection_sum as f64,
            )? as f32,
            projection_floor: number_or(
                "projection_floor",
                defaults.projection_floor as f64,
            )? as f32,
            projection_cap: number_or(
                "projection_cap",
                defaults.projection_cap as f64,
            )? as f32,
            projection_uniform_reply: number_or(
                "projection_uniform_reply",
                defaults.projection_uniform_reply as f64,
            )? as f32,
            prediction_adaptation_scale: number_or(
                "prediction_adaptation_scale",
                defaults.prediction_adaptation_scale as f64,
            )? as f32,
            num_signals: number_or("num_signals", 2.0)? as usize,
            num_actions: number_or("num_actions", 2.0)? as usize,
            prediction_neurons_per_channel: number_or("prediction_neurons_per_channel", defaults.prediction_neurons_per_channel as f64)? as usize,
            prediction_bias: number_or("prediction_bias", defaults.prediction_bias as f64)? as f32,
            homeostasis_enabled: value
                .get("homeostasis_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            activity_target: number_or("activity_target", defaults.activity_target as f64)? as f32,
            homeostasis_alpha: number_or("homeostasis_alpha", defaults.homeostasis_alpha as f64)? as f32,
            homeostasis_interval_microsteps: number_or("homeostasis_interval_microsteps", defaults.homeostasis_interval_microsteps as f64)? as u32,
        };
        config.validate()?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_valid_and_roundtrips() {
        let config = BrainConfig::default();
        config.validate().unwrap();
        let parsed = BrainConfig::from_value(&config.to_value()).unwrap();
        assert_eq!(config, parsed);
    }

    #[test]
    fn plasticity_modes_roundtrip() {
        for mode in [
            PlasticityMode::Off,
            PlasticityMode::StdpOnly,
            PlasticityMode::PredictiveError,
            PlasticityMode::ModulatedTrace,
        ] {
            let config = BrainConfig {
                plasticity_mode: mode,
                ..Default::default()
            };
            let parsed = BrainConfig::from_value(&config.to_value()).unwrap();
            assert_eq!(parsed.plasticity_mode, mode);
        }
        assert!(PlasticityMode::from_name("bogus").is_err());
    }

    #[test]
    fn rejects_broken_configs() {
        assert!(BrainConfig { num_neurons: 1, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { excitatory_ratio: 0.3, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { membrane_decay: 1.5, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { threshold_base: -1.0, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { weight_min: 1.0, weight_max: 0.5, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { learning_rate: 2.0, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { eligibility_decay: 1.0, ..Default::default() }.validate().is_err());
        assert!(BrainConfig { activity_target: 0.9, ..Default::default() }.validate().is_err());
    }
}
