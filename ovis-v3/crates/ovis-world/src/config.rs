use ovis_core::json::Value;
use ovis_core::sha256::Sha256;
use ovis_core::{OvisError, Result};

/// Bounds of one canary world.  Every field is a declared engineering
/// parameter, not a claim about nature.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldConfig {
    pub seed: u64,
    /// Number of discrete signal channels; exactly one is active per tick.
    pub num_signals: u8,
    /// Number of interaction slots (candidate actions besides `Rest`).
    pub num_actions: u8,
    /// Probability that the observed active channel is replaced by a random
    /// other channel.  The hidden mapping keys on the true signal.
    pub noise_prob: f64,
    /// Visible energy added on a productive interaction.
    pub reward_gain: f32,
    /// Visible energy removed on an unproductive interaction.
    pub penalty: f32,
    /// Visible energy cost charged for every action, including rest.
    pub action_cost: f32,
    /// Visible energy recovered by resting.
    pub rest_gain: f32,
    pub energy_start: f32,
    pub energy_floor: f32,
    /// Tick at which the hidden mapping is redrawn once; 0 disables shifts.
    pub rule_shift_tick: u64,
    pub observation_schema: u32,
    pub outcome_schema: u32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        WorldConfig {
            seed: 20261024,
            num_signals: 4,
            num_actions: 3,
            noise_prob: 0.05,
            reward_gain: 0.5,
            penalty: 0.3,
            action_cost: 0.05,
            rest_gain: 0.15,
            energy_start: 20.0,
            energy_floor: 0.0,
            rule_shift_tick: 0,
            observation_schema: 1,
            outcome_schema: 1,
        }
    }
}

impl WorldConfig {
    pub fn validate(&self) -> Result<()> {
        if self.num_signals < 2 {
            return Err(OvisError::Config("num_signals must be >= 2".into()));
        }
        if self.num_actions < 2 {
            return Err(OvisError::Config("num_actions must be >= 2".into()));
        }
        if !(0.0..0.5).contains(&self.noise_prob) || !self.noise_prob.is_finite() {
            return Err(OvisError::Config("noise_prob must be in [0, 0.5)".into()));
        }
        for (name, value) in [
            ("reward_gain", self.reward_gain),
            ("penalty", self.penalty),
            ("action_cost", self.action_cost),
            ("rest_gain", self.rest_gain),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(OvisError::Config(format!("{name} must be finite and >= 0")));
            }
        }
        if !self.energy_floor.is_finite() || !self.energy_start.is_finite() {
            return Err(OvisError::Config("energy bounds must be finite".into()));
        }
        if self.energy_floor < 0.0 || self.energy_start < self.energy_floor {
            return Err(OvisError::Config(
                "energy_start must be >= energy_floor >= 0".into(),
            ));
        }
        Ok(())
    }

    pub fn to_value(&self) -> Value {
        Value::object()
            .set("seed", self.seed)
            .set("num_signals", self.num_signals)
            .set("num_actions", self.num_actions)
            .set("noise_prob", self.noise_prob)
            .set("reward_gain", self.reward_gain)
            .set("penalty", self.penalty)
            .set("action_cost", self.action_cost)
            .set("rest_gain", self.rest_gain)
            .set("energy_start", self.energy_start)
            .set("energy_floor", self.energy_floor)
            .set("rule_shift_tick", self.rule_shift_tick)
            .set("observation_schema", self.observation_schema)
            .set("outcome_schema", self.outcome_schema)
    }

    pub fn from_value(value: &Value) -> Result<WorldConfig> {
        let num = |key: &str| -> Result<f64> {
            value
                .get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| OvisError::Config(format!("world.{key} must be a number")))
        };
        let integer = |key: &str| -> Result<u64> {
            value
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| OvisError::Config(format!("world.{key} must be a uint")))
        };
        let config = WorldConfig {
            // The effective seed always arrives from project.seed via the
            // experiment config; a bare world config defaults to 0.
            seed: integer("seed").unwrap_or(0),
            num_signals: integer("num_signals")? as u8,
            num_actions: integer("num_actions")? as u8,
            noise_prob: num("noise_prob")?,
            reward_gain: num("reward_gain")? as f32,
            penalty: num("penalty")? as f32,
            action_cost: num("action_cost")? as f32,
            rest_gain: num("rest_gain")? as f32,
            energy_start: num("energy_start")? as f32,
            energy_floor: num("energy_floor")? as f32,
            rule_shift_tick: integer("rule_shift_tick")?,
            observation_schema: integer("observation_schema")? as u32,
            outcome_schema: integer("outcome_schema")? as u32,
        };
        config.validate()?;
        Ok(config)
    }

    /// Canonical JSON (sorted keys, compact) for identity hashing.
    pub fn canonical_json(&self) -> Result<String> {
        self.to_value().to_json()
    }

    pub fn sha256_hex(&self) -> Result<String> {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical_json()?.as_bytes());
        Ok(ovis_core::sha256::to_hex(&hasher.finalize()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_is_exact() {
        let config = WorldConfig::default();
        let parsed = WorldConfig::from_value(&config.to_value()).unwrap();
        assert_eq!(config, parsed);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let bad = WorldConfig { num_signals: 1, ..Default::default() };
        assert!(bad.validate().is_err());
        let bad = WorldConfig { noise_prob: 0.7, ..Default::default() };
        assert!(bad.validate().is_err());
        let bad = WorldConfig { energy_start: -1.0, ..Default::default() };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn canonical_json_is_sorted_and_stable() {
        let config = WorldConfig::default();
        assert_eq!(config.canonical_json().unwrap(), config.canonical_json().unwrap());
        assert!(config.sha256_hex().unwrap().len() == 64);
    }
}
