use crate::ids::PredictionId;
use crate::observation::RewardChannel;

/// Probability mass over the reward channels of the upcoming outcome.
/// Probabilities are finite and normalised before publication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutcomeProbability {
    pub channel: RewardChannel,
    pub probability: f32,
}

/// A prediction published strictly before the outcome it talks about.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub id: PredictionId,
    pub tick: u64,
    /// Expected activation of each sensory channel for the next observation.
    pub predicted_observation: Vec<f32>,
    pub predicted_outcomes: Vec<OutcomeProbability>,
    /// Self-reported uncertainty in `[0, 1]`; evidence-count based, not an
    /// accuracy claim.
    pub uncertainty: f32,
    pub evidence_count: u32,
    pub model_revision: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictionScore {
    pub prediction_id: PredictionId,
    pub brier: f64,
    pub log_loss: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PredictionError {
    pub prediction_id: PredictionId,
    pub observed_vs_predicted: Vec<f32>,
    pub scalar_surprise: f64,
}

/// Multi-class Brier score for one realised channel index.
pub fn brier_score(probabilities: &[f32], realized: usize) -> f64 {
    let mut total = 0.0f64;
    for (index, probability) in probabilities.iter().enumerate() {
        let target = if index == realized { 1.0 } else { 0.0 };
        let delta = *probability as f64 - target;
        total += delta * delta;
    }
    total
}

/// Natural log loss of the realised channel; `None` when its mass is zero.
pub fn log_loss(probabilities: &[f32], realized: usize) -> Option<f64> {
    probabilities
        .get(realized)
        .filter(|probability| **probability > 0.0)
        .map(|probability| -f64::ln(*probability as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brier_of_uniform_three_class() {
        let probabilities = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        assert!((brier_score(&probabilities, 0) - 2.0 / 3.0).abs() < 1e-9);
        assert!((brier_score(&probabilities, 2) - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn brier_of_perfect_prediction_is_zero() {
        let probabilities = [1.0, 0.0, 0.0];
        assert!(brier_score(&probabilities, 0).abs() < 1e-12);
        assert!((brier_score(&probabilities, 1) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn log_loss_behaviour() {
        let probabilities = [0.5f32, 0.25, 0.25];
        assert!((log_loss(&probabilities, 0).unwrap() - -f64::ln(0.5)).abs() < 1e-9);
        assert_eq!(log_loss(&[0.0f32, 1.0, 0.0], 0), None);
    }
}
