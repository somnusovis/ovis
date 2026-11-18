//! Needs and affect dynamics (Phase 7).
//!
//! Every dimension has its own input source, alpha/beta pair and bounds,
//! per the plan's requirement not to blanket all emotions with one formula.
//! Nothing here claims subjective experience; these are bounded internal
//! variables with declared inputs and measurable effects.
use ovis_core::json::Value;
use ovis_core::observation::RewardChannel;

#[derive(Debug, Clone, PartialEq)]
pub struct AffectConfig {
    pub enabled: bool,
    pub influence_action_selection: bool,
    pub influence_plasticity: bool,
    /// Increase rates per dimension.
    pub alpha_valence: f32,
    pub alpha_arousal: f32,
    pub alpha_frustration: f32,
    pub alpha_relief: f32,
    /// Baseline recovery rates per dimension.
    pub beta_valence: f32,
    pub beta_arousal: f32,
    pub beta_frustration: f32,
    pub beta_relief: f32,
}

impl Default for AffectConfig {
    fn default() -> Self {
        AffectConfig {
            enabled: false,
            influence_action_selection: false,
            influence_plasticity: false,
            alpha_valence: 0.20,
            alpha_arousal: 0.50,
            alpha_frustration: 0.30,
            alpha_relief: 0.40,
            beta_valence: 0.05,
            beta_arousal: 0.10,
            beta_frustration: 0.04,
            beta_relief: 0.08,
        }
    }
}

impl AffectConfig {
    pub fn to_value(&self) -> Value {
        Value::object()
            .set("enabled", self.enabled)
            .set("influence_action_selection", self.influence_action_selection)
            .set("influence_plasticity", self.influence_plasticity)
            .set("alpha_valence", self.alpha_valence)
            .set("alpha_arousal", self.alpha_arousal)
            .set("alpha_frustration", self.alpha_frustration)
            .set("alpha_relief", self.alpha_relief)
            .set("beta_valence", self.beta_valence)
            .set("beta_arousal", self.beta_arousal)
            .set("beta_frustration", self.beta_frustration)
            .set("beta_relief", self.beta_relief)
    }

    pub fn from_value(value: &Value) -> AffectConfig {
        let f = |key: &str| value.get(key).and_then(Value::as_f32);
        let b = |key: &str| value.get(key).and_then(Value::as_bool);
        let defaults = AffectConfig::default();
        AffectConfig {
            enabled: b("enabled").unwrap_or(false),
            influence_action_selection: b("influence_action_selection").unwrap_or(false),
            influence_plasticity: b("influence_plasticity").unwrap_or(false),
            alpha_valence: f("alpha_valence").unwrap_or(defaults.alpha_valence),
            alpha_arousal: f("alpha_arousal").unwrap_or(defaults.alpha_arousal),
            alpha_frustration: f("alpha_frustration").unwrap_or(defaults.alpha_frustration),
            alpha_relief: f("alpha_relief").unwrap_or(defaults.alpha_relief),
            beta_valence: f("beta_valence").unwrap_or(defaults.beta_valence),
            beta_arousal: f("beta_arousal").unwrap_or(defaults.beta_arousal),
            beta_frustration: f("beta_frustration").unwrap_or(defaults.beta_frustration),
            beta_relief: f("beta_relief").unwrap_or(defaults.beta_relief),
        }
    }
}

/// Internal need variables derived only from visible quantities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriveState {
    /// 1 - energy/comfort, clamped to [0, 1].
    pub energy_need: f32,
    /// From predictor uncertainty: high uncertainty -> high novelty need.
    pub novelty_need: f32,
    /// 1 - recent success rate.
    pub competence_need: f32,
}

impl Default for DriveState {
    fn default() -> Self {
        DriveState {
            energy_need: 0.5,
            novelty_need: 1.0,
            competence_need: 1.0,
        }
    }
}

impl DriveState {
    pub fn update(&mut self, energy: f32, comfort: f32, uncertainty: f32, success_rate: f32) {
        self.energy_need = (1.0 - energy / comfort.max(1e-6)).clamp(0.0, 1.0);
        self.novelty_need = uncertainty.clamp(0.0, 1.0);
        self.competence_need = (1.0 - success_rate.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    }

    pub fn to_value(&self) -> Value {
        Value::object()
            .set("energy_need", self.energy_need)
            .set("novelty_need", self.novelty_need)
            .set("competence_need", self.competence_need)
    }

    pub fn from_value(value: &Value) -> DriveState {
        let f = |key: &str| value.get(key).and_then(Value::as_f32).unwrap_or(0.0);
        DriveState {
            energy_need: f("energy_need"),
            novelty_need: f("novelty_need"),
            competence_need: f("competence_need"),
        }
    }
}

/// Affect-related internal state.  `threat` is intentionally absent: the
/// canary world has no threat source, and the plan forbids inventing one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffectState {
    /// [-1, 1]
    pub valence: f32,
    /// [0, 1]
    pub arousal: f32,
    /// [0, 1]
    pub frustration: f32,
    /// [0, 1]
    pub relief: f32,
    pub last_update_tick: u64,
}

impl Default for AffectState {
    fn default() -> Self {
        AffectState {
            valence: 0.0,
            arousal: 0.0,
            frustration: 0.0,
            relief: 0.0,
            last_update_tick: 0,
        }
    }
}

impl AffectState {
    /// Event appraisal from visible quantities only: the settled channel,
    /// the visible energy delta, the bounded surprise of this tick and the
    /// frustration pressure (recent repeated losses) supplied by the caller.
    pub fn update(
        &mut self,
        config: &AffectConfig,
        channel: RewardChannel,
        energy_delta: f32,
        surprise: f64,
        loss_streak: u32,
        tick: u64,
    ) -> Vec<&'static str> {
        let mut reasons = Vec::new();
        let mut valence_event = 0.0f32;
        match channel {
            RewardChannel::Gain => {
                valence_event += config.alpha_valence;
                self.relief += config.alpha_relief * (1.0 + loss_streak.min(3) as f32 * 0.25);
                reasons.push("gain");
            }
            RewardChannel::Loss => {
                valence_event -= config.alpha_valence;
                self.frustration += config.alpha_frustration * (1.0 + loss_streak.min(3) as f32 * 0.25);
                reasons.push("loss");
            }
            RewardChannel::Neutral => reasons.push("neutral"),
        }
        // Visible energy change also feeds valence, normalised.
        valence_event += config.alpha_valence * (energy_delta / 0.5).clamp(-1.0, 1.0) * 0.5;
        self.valence = (self.valence + valence_event).clamp(-1.0, 1.0);

        let arousal_event = config.alpha_arousal * (surprise.clamp(0.0, 1.0) as f32);
        self.arousal = (self.arousal + arousal_event).clamp(0.0, 1.0);
        if arousal_event > 0.0 {
            reasons.push("surprise");
        }

        // Baseline recovery.
        self.valence -= config.beta_valence * self.valence;
        self.arousal -= config.beta_arousal * self.arousal;
        self.frustration = (self.frustration - config.beta_frustration * self.frustration).clamp(0.0, 1.0);
        self.relief = (self.relief - config.beta_relief * self.relief).clamp(0.0, 1.0);
        self.last_update_tick = tick;
        reasons
    }

    /// Bounded bias for action utilities: arousal and frustration push
    /// towards interaction over rest, valence modulates gently.
    pub fn action_bias(&self) -> f32 {
        (0.25 * self.arousal + 0.25 * self.frustration - 0.10 * self.valence.clamp(-1.0, 0.0))
            .clamp(-0.5, 0.5)
    }

    /// Multiplier for plasticity gates, bounded to [0.5, 1.5].
    pub fn plasticity_scale(&self) -> f32 {
        (1.0 + 0.5 * self.arousal - 0.25 * self.relief).clamp(0.5, 1.5)
    }

    pub fn to_value(&self) -> Value {
        Value::object()
            .set("valence", self.valence)
            .set("arousal", self.arousal)
            .set("frustration", self.frustration)
            .set("relief", self.relief)
            .set("last_update_tick", self.last_update_tick)
    }

    pub fn from_value(value: &Value) -> AffectState {
        let f = |key: &str| value.get(key).and_then(Value::as_f32).unwrap_or(0.0);
        AffectState {
            valence: f("valence"),
            arousal: f("arousal"),
            frustration: f("frustration"),
            relief: f("relief"),
            last_update_tick: value
                .get("last_update_tick")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> AffectConfig {
        AffectConfig::default()
    }

    #[test]
    fn gains_raise_relief_and_valence_then_recover() {
        let mut affect = AffectState::default();
        affect.update(&config(), RewardChannel::Gain, 0.45, 0.1, 0, 1);
        assert!(affect.relief > 0.0);
        assert!(affect.valence > 0.0);
        let peak_relief = affect.relief;
        for tick in 2..60 {
            affect.update(&config(), RewardChannel::Neutral, 0.0, 0.0, 0, tick);
        }
        assert!(affect.relief < peak_relief * 0.5, "relief must decay");
        assert!(affect.valence.abs() < 0.2, "valence must return towards baseline");
    }

    #[test]
    fn repeated_losses_build_frustration_faster_than_single_ones() {
        // Small alpha keeps both runs below the saturation ceiling.
        let gentle = AffectConfig { alpha_frustration: 0.05, ..config() };
        let mut streaky = AffectState::default();
        let mut single = AffectState::default();
        for tick in 0..10u64 {
            streaky.update(&gentle, RewardChannel::Loss, -0.35, 0.2, 5, tick);
            single.update(&gentle, RewardChannel::Loss, -0.35, 0.2, 0, tick);
        }
        assert!(
            streaky.frustration > single.frustration,
            "streaky {} vs single {}",
            streaky.frustration,
            single.frustration
        );
        assert!(streaky.frustration < 1.0);
    }

    #[test]
    fn bounds_hold_under_extremes() {
        let mut affect = AffectState::default();
        for tick in 0..500u64 {
            affect.update(&config(), RewardChannel::Loss, -10.0, 1.0, 9, tick);
        }
        assert!((-1.0..=1.0).contains(&affect.valence));
        assert!((0.0..=1.0).contains(&affect.arousal));
        assert!((0.0..=1.0).contains(&affect.frustration));
        for tick in 500..1000u64 {
            affect.update(&config(), RewardChannel::Gain, 10.0, 1.0, 0, tick);
        }
        assert!((-1.0..=1.0).contains(&affect.valence));
        assert!((0.0..=1.0).contains(&affect.relief));
    }

    #[test]
    fn surprise_drives_arousal_and_decays_without_events() {
        let mut affect = AffectState::default();
        affect.update(&config(), RewardChannel::Neutral, 0.0, 1.0, 0, 1);
        assert!(affect.arousal > 0.3);
        let peak = affect.arousal;
        affect.update(&config(), RewardChannel::Neutral, 0.0, 0.0, 0, 2);
        assert!(affect.arousal < peak);
    }

    #[test]
    fn drive_update_uses_visible_quantities_only() {
        let mut drives = DriveState::default();
        drives.update(5.0, 20.0, 0.8, 0.25);
        assert!((drives.energy_need - 0.75).abs() < 1e-6);
        assert!((drives.novelty_need - 0.8).abs() < 1e-6);
        assert!((drives.competence_need - 0.75).abs() < 1e-6);
    }

    #[test]
    fn codec_roundtrip() {
        let mut affect = AffectState::default();
        affect.update(&config(), RewardChannel::Loss, -0.3, 0.5, 2, 9);
        let parsed = AffectState::from_value(&affect.to_value());
        assert_eq!(parsed, affect);
        let mut drives = DriveState::default();
        drives.update(8.0, 20.0, 0.3, 0.6);
        assert_eq!(DriveState::from_value(&drives.to_value()), drives);
    }
}
