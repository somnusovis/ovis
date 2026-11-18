use ovis_core::json::Value;
use ovis_core::observation::RewardChannel;
use ovis_core::prediction::OutcomeProbability;
use ovis_core::{OvisError, Result};

/// Online predictor backends.  The statistical counting model is the Phase-2
/// baseline the spiking predictor must beat; it is deliberately simple and
/// bounded.
#[derive(Debug, Clone, PartialEq)]
pub enum Predictor {
    /// Fixed uniform prior over channels; never learns.
    Uniform,
    /// Bounded state/action statistics: Laplace counts per
    /// (signal, action) over reward channels.
    Counting(CountingPredictor),
    /// Hand-designed diagnostic table (declared, not learned): acts on the
    /// z cue or the x signal with fixed train-time beliefs.  Never adapts,
    /// so U2 reversal must collapse a z-table exactly as designed.
    Heuristic(HeuristicSpec),
}

/// Construction spec of a hand-designed predictor; probabilities are pure
/// functions of it, so checkpoints need no table copy.
#[derive(Debug, Clone, PartialEq)]
pub struct HeuristicSpec {
    /// "cue" follows z, "signal" follows x.
    pub feature: &'static str,
    /// Believed P(feature bit == m), from the training correlation.
    pub correlation: f64,
    pub success_prob: f64,
    pub mismatch_prob: f64,
    pub num_signals: usize,
    /// Interaction slots (rest is slot index == num_actions).
    pub num_actions: usize,
}

impl HeuristicSpec {
    fn probabilities(&self, signal: u8, action_slot: u8) -> [f32; 3] {
        if action_slot as usize >= self.num_actions {
            // Rest / probe: the declared neutral.
            return [0.0, 1.0, 0.0];
        }
        // Decode the followed bit from the fixed 36-channel layout
        // i = x*18 + z*9 + shape*3 + color.
        let bit = if self.feature == "cue" {
            (signal as usize % 18) / 9
        } else {
            (signal as usize) / 18
        };
        let agrees = (action_slot as usize) == bit;
        let p_gain = if agrees {
            self.correlation * self.success_prob + (1.0 - self.correlation) * self.mismatch_prob
        } else {
            (1.0 - self.correlation) * self.success_prob + self.correlation * self.mismatch_prob
        };
        [p_gain as f32, 0.0, (1.0 - p_gain) as f32]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CountingPredictor {
    num_signals: usize,
    num_actions: usize,
    counts: Vec<Vec<[u32; 3]>>,
    observations_seen: u64,
    prior_weight: f32,
}

impl CountingPredictor {
    pub fn new(num_signals: usize, num_actions: usize) -> Self {
        CountingPredictor {
            num_signals,
            num_actions,
            counts: vec![vec![[1, 1, 1]; num_actions.max(1)]; num_signals.max(1)],
            observations_seen: 0,
            prior_weight: 1.0,
        }
    }

    pub fn observations_seen(&self) -> u64 {
        self.observations_seen
    }
}

impl Predictor {
    /// Canonical-order probability vector over `RewardChannel::ALL`.
    pub fn outcome_probabilities(&self, signal: u8, action_slot: u8) -> Vec<OutcomeProbability> {
        match self {
            Predictor::Heuristic(spec) => spec
                .probabilities(signal, action_slot)
                .iter()
                .zip(RewardChannel::ALL.iter())
                .map(|(probability, channel)| OutcomeProbability {
                    channel: *channel,
                    probability: *probability,
                })
                .collect(),
            Predictor::Uniform => RewardChannel::ALL
                .iter()
                .map(|channel| OutcomeProbability {
                    channel: *channel,
                    probability: 1.0 / RewardChannel::ALL.len() as f32,
                })
                .collect(),
            Predictor::Counting(model) => {
                let signal = (signal as usize).min(model.num_signals - 1);
                let slot = (action_slot as usize).min(model.num_actions - 1);
                let counts = &model.counts[signal][slot];
                let total: f32 = counts.iter().map(|count| *count as f32).sum();
                RewardChannel::ALL
                    .iter()
                    .enumerate()
                    .map(|(index, channel)| OutcomeProbability {
                        channel: *channel,
                        probability: counts[index] as f32 / total,
                    })
                    .collect()
            }
        }
    }

    /// Prior expectation of each sensory channel for the next observation.
    pub fn observation_prior(&self, num_channels: usize) -> Vec<f32> {
        vec![1.0 / num_channels as f32; num_channels]
    }

    /// Learn from one settled outcome.  Called strictly after scoring.
    pub fn observe(&mut self, signal: u8, action_slot: u8, channel: RewardChannel) {
        match self {
            Predictor::Uniform | Predictor::Heuristic(_) => {}
            Predictor::Counting(model) => {
                let signal = (signal as usize).min(model.num_signals - 1);
                let slot = (action_slot as usize).min(model.num_actions - 1);
                model.counts[signal][slot][channel.index()] += 1;
                model.observations_seen += 1;
            }
        }
    }

    #[cfg(test)]
    fn heuristic_tables_declared_and_frozen() {
        let cue = Predictor::Heuristic(HeuristicSpec {
            feature: "cue",
            correlation: 0.9,
            success_prob: 0.9,
            mismatch_prob: 0.1,
            num_signals: 36,
            num_actions: 2,
        });
        // Channel layout: i = x*18 + z*9 + ... Take z=1, x=0.
        let signal = 9u8; // x=0, z=1
        let agree = cue.outcome_probabilities(signal, 1);
        let disagree = cue.outcome_probabilities(signal, 0);
        let sum: f32 = agree.iter().map(|e| e.probability).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(agree[0].probability > 0.8, "cue agreement ~0.82");
        assert!(disagree[0].probability < 0.2);
        // Never learns: observe changes nothing.
        let mut mutable = cue.clone();
        mutable.observe(signal, 1, RewardChannel::Loss);
        assert_eq!(mutable.outcome_probabilities(signal, 1), agree);
    }

    pub fn evidence_count(&self) -> u32 {
        match self {
            Predictor::Uniform | Predictor::Heuristic(_) => 0,
            Predictor::Counting(model) => model.observations_seen.min(u32::MAX as u64) as u32,
        }
    }

    pub fn model_revision(&self) -> u64 {
        match self {
            Predictor::Uniform | Predictor::Heuristic(_) => 0,
            Predictor::Counting(model) => model.observations_seen,
        }
    }

    pub fn uncertainty(&self) -> f32 {
        match self {
            Predictor::Uniform => 1.0,
            // Evidence-count based uncertainty: the share of the uniform
            // prior that the evidence has not yet displaced.  Not an
            // accuracy claim.
            Predictor::Counting(model) => {
                let evidence = model.observations_seen as f32;
                (model.prior_weight / (model.prior_weight + evidence)).clamp(0.0, 1.0)
            }
            // Hand-designed tables never accumulate evidence.
            Predictor::Heuristic(_) => 1.0,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Predictor::Uniform => "uniform",
            Predictor::Counting(_) => "counting",
            Predictor::Heuristic(spec) => spec.feature,
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Predictor::Uniform => Value::object().set("kind", "uniform"),
            Predictor::Heuristic(spec) => Value::object()
                .set("kind", "heuristic")
                .set("feature", spec.feature)
                .set("correlation", spec.correlation)
                .set("success_prob", spec.success_prob)
                .set("mismatch_prob", spec.mismatch_prob)
                .set("num_signals", spec.num_signals)
                .set("num_actions", spec.num_actions),
            Predictor::Counting(model) => {
                let mut cells = Vec::with_capacity(model.counts.len());
                for per_action in &model.counts {
                    let mut row = Vec::with_capacity(per_action.len());
                    for counts in per_action {
                        row.push(Value::Array(
                            counts.iter().map(|count| Value::Int(*count as i64)).collect(),
                        ));
                    }
                    cells.push(Value::Array(row));
                }
                Value::object()
                    .set("kind", "counting")
                    .set("num_signals", model.num_signals)
                    .set("num_actions", model.num_actions)
                    .set("observations_seen", model.observations_seen)
                    .set("prior_weight", model.prior_weight)
                    .set("counts", Value::Array(cells))
            }
        }
    }

    pub fn from_value(value: &Value) -> Result<Predictor> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| OvisError::Storage("predictor.kind missing".into()))?;
        match kind {
            "uniform" => Ok(Predictor::Uniform),
            "heuristic" => Ok(Predictor::Heuristic(HeuristicSpec {
                feature: match value.get("feature").and_then(Value::as_str) {
                    Some("cue") => "cue",
                    _ => "signal",
                },
                correlation: value.get("correlation").and_then(Value::as_f64).unwrap_or(0.9),
                success_prob: value.get("success_prob").and_then(Value::as_f64).unwrap_or(0.9),
                mismatch_prob: value.get("mismatch_prob").and_then(Value::as_f64).unwrap_or(0.1),
                num_signals: value.get("num_signals").and_then(Value::as_u64).unwrap_or(36)
                    as usize,
                num_actions: value.get("num_actions").and_then(Value::as_u64).unwrap_or(2)
                    as usize,
            })),
            "counting" => {
                let num_signals = value
                    .get("num_signals")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| OvisError::Storage("counting.num_signals missing".into()))?
                    as usize;
                let num_actions = value
                    .get("num_actions")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| OvisError::Storage("counting.num_actions missing".into()))?
                    as usize;
                let mut counts = Vec::with_capacity(num_signals);
                let cells = value
                    .get("counts")
                    .and_then(Value::as_array)
                    .ok_or_else(|| OvisError::Storage("counting.counts missing".into()))?;
                for per_action in cells {
                    let row_value = per_action
                        .as_array()
                        .ok_or_else(|| OvisError::Storage("counting row must be array".into()))?;
                    let mut row = Vec::with_capacity(row_value.len());
                    for triple in row_value {
                        let cells = triple.as_array().ok_or_else(|| {
                            OvisError::Storage("counting cell must be a triple".into())
                        })?;
                        if cells.len() != 3 {
                            return Err(OvisError::Storage("counting cell must have 3 entries".into()));
                        }
                        let mut entry = [0u32; 3];
                        for (index, cell) in cells.iter().enumerate() {
                            entry[index] = cell
                                .as_u64()
                                .ok_or_else(|| {
                                    OvisError::Storage("counting cell must be uint".into())
                                })? as u32;
                        }
                        row.push(entry);
                    }
                    counts.push(row);
                }
                Ok(Predictor::Counting(CountingPredictor {
                    num_signals,
                    num_actions,
                    counts,
                    observations_seen: value
                        .get("observations_seen")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    prior_weight: value
                        .get("prior_weight")
                        .and_then(Value::as_f32)
                        .unwrap_or(1.0),
                }))
            }
            other => Err(OvisError::Storage(format!("unknown predictor kind {other}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_prior_is_canonical() {
        let predictor = Predictor::Uniform;
        let probabilities = predictor.outcome_probabilities(2, 1);
        assert_eq!(probabilities.len(), 3);
        let total: f32 = probabilities.iter().map(|entry| entry.probability).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn counting_predictor_learns_the_conditioned_channel() {
        let mut predictor = Predictor::Counting(CountingPredictor::new(2, 2));
        for _ in 0..30 {
            predictor.observe(1, 0, RewardChannel::Gain);
        }
        let probabilities = predictor.outcome_probabilities(1, 0);
        let gain = probabilities[0].probability;
        assert!(gain > 0.9, "gain probability {gain}");
        // A different cell is still near-uniform.
        let other = predictor.outcome_probabilities(0, 1);
        assert!((other[0].probability - 1.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn counting_predictor_codec_roundtrip() {
        let mut predictor = Predictor::Counting(CountingPredictor::new(3, 2));
        predictor.observe(0, 1, RewardChannel::Loss);
        predictor.observe(0, 1, RewardChannel::Loss);
        predictor.observe(2, 0, RewardChannel::Neutral);
        let encoded = predictor.to_value();
        let decoded = Predictor::from_value(&encoded).unwrap();
        assert_eq!(decoded, predictor);
    }
}
