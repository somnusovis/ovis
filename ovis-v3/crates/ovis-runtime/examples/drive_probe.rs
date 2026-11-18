//! Mechanism-level instrumentation: dump per-channel drive, per-source
//! projection shares and P firing rates for one deterministic stream.
//! Fixed policy: act on x (the stable rule). Train-stage correlations.
use ovis_brain::PlasticityMode;
use ovis_core::rng::Rng;
use ovis_runtime::SpikingBrain;

fn channel_of(x: u8, z: u8, shape: u8, color: u8) -> u8 {
    x * 18 + z * 9 + shape * 3 + color
}

fn main() {
    let config = ovis_brain::BrainConfig {
        num_neurons: 256,
        connection_probability: 0.08,
        microsteps_per_world_tick: 4,
        plasticity_mode: PlasticityMode::PredictiveError,
        learning_rate: 0.4,
        eligibility_decay: 0.95,
        prediction_neurons_per_channel: 3,
        prediction_bias: 0.15,
        structured_readout_projection: true,
        conjunctive_inputs: true,
        projection_competition: true,
        projection_sum: 2.7,
        projection_cap: 0.72,
        projection_uniform_reply: 0.05,
        projection_floor: 0.03,
        prediction_adaptation_scale: 0.25,
        homeostasis_enabled: false,
        ..Default::default()
    };
    let mut brain = SpikingBrain::new(config, 7, 36, 2, 1.5, 2.5, true).unwrap();

    let mut rng = Rng::seed_from_u64(2026);
    let mut dump_at = [10usize, 50, 100, 300, 500, 599];
    let mut dump_index = 0;

    for tick in 0..600u64 {
        // World synthesis: m uniform; x = m w.p. .85; z = m w.p. .90.
        let m = rng.next_bounded(2) as u8;
        let x = if rng.next_f64() < 0.85 { m } else { 1 - m };
        let z = if rng.next_f64() < 0.90 { m } else { 1 - m };
        let shape = (rng.next_bounded(6) / 3) as u8;
        let color = (rng.next_bounded(6) % 3) as u8;
        let signal = channel_of(x, z, shape, color);
        let action = x; // x-following policy: conditional target p(Gain|x-match)=0.78
        let prediction = brain.predict(signal, action).unwrap();
        // Outcome: Gain w.p. .90 when the action matches m, else w.p. .10.
        let realized_gain = rng.next_f64() < if action == m { 0.90 } else { 0.10 };
        let errors = [
            if realized_gain { 1.0 } else { 0.0 } - prediction[0],
            -prediction[1],
            if realized_gain { 0.0 } else { 1.0 } - prediction[2],
        ];
        brain.learn(&errors).unwrap();

        if dump_index < dump_at.len() && tick as usize == dump_at[dump_index] {
            dump_index += 1;
            let network = brain.debug_network();
            let ranges = network.population_ranges();
            let per_channel = network.config().prediction_neurons_per_channel;
            let drives = network.read_prediction_drive();
            // Weight shares of the ACTIVE S neuron into each channel group.
            let s_neuron = x as usize; // S = first 36 neurons; x bit = neuron x*18..? S layout: signal index IS the neuron id.
            let active_s = signal as usize;
            let mut shares = [0.0f32; 3];
            for (target, weight) in network.out_edges(active_s) {
                let t = target as usize;
                if ranges.prediction.contains(&t) {
                    shares[(t - ranges.prediction.start) / per_channel] += weight;
                }
            }
            let _ = s_neuron;
            // P firing rates per channel.
            let mut rates = [0.0f32; 3];
            for c in 0..3 {
                let start = ranges.prediction.start + c * per_channel;
                let mut sum = 0.0;
                for n in start..start + per_channel {
                    sum += network.rate_trace(n);
                }
                rates[c] = sum / per_channel as f32;
            }
                        let (d0, d1, d2) = brain.debug_probes_drives(signal);
            if tick as usize == 599 {
                let (negatives, sums, drives) = brain.debug_audit();
                println!(
                    "AUDIT negatives={negatives} channel_sums=[{:.2},{:.2},{:.2}] live_P_drives={:?}",
                    sums[0], sums[1], sums[2],
                    drives.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>()
                );
                break;
            }
            println!(
                "tick {:>3} p=[{:.3},{:.3},{:.3}] drives a0=[{:.3},{:.3},{:.3}] a1=[{:.3},{:.3},{:.3}] rest=[{:.3},{:.3},{:.3}]",
                tick,
                prediction[0], prediction[1], prediction[2],
                d0[0], d0[1], d0[2],
                d1[0], d1[1], d1[2],
                d2[0], d2[1], d2[2],
            );
        }
    }
    let _ = &mut dump_at;
}
