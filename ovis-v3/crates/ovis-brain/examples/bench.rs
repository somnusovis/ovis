//! Kernel benchmark at the plan's development scales (256/512 neurons).
//!
//! Run: cargo run --release --offline --example bench -p ovis-brain
use ovis_brain::{BrainConfig, Network};
use ovis_core::rng::Rng;

fn bench(num_neurons: usize, ticks: u64) {
    let config = BrainConfig { num_neurons, ..Default::default() };
    let mut network = Network::new(config.clone(), 20261025).unwrap();
    let synapses = network.num_synapses();
    let mut rng = Rng::seed_from_u64(20261025);
    let mut total_spikes = 0u64;
    let mut total_edge_traversals = 0u64;

    let started = std::time::Instant::now();
    for _ in 0..ticks {
        let currents: Vec<f32> = (0..num_neurons)
            .map(|_| if rng.next_f64() < 0.05 { 1.5 } else { 0.0 })
            .collect();
        network.push_input(&currents).unwrap();
        let activity = network.world_tick();
        total_spikes += activity.spikes;
        total_edge_traversals += activity.edge_traversals;
    }
    let elapsed = started.elapsed().as_secs_f64();

    // State footprint (f32/bits per neuron + u32/f32 per edge), plus CSR.
    let bytes = num_neurons * (6 * 4 + 8 + 8)      // membrane..refractory, traces, counters
        + synapses * (4 + 4 + 4)                    // target, weight, future eligibility
        + (num_neurons + 1) * 4;
    println!(
        "neurons={num_neurons:>4} synapses={synapses:>6} | {ticks} ticks in {elapsed:.3}s \
         => {:>8.0} ticks/s | spikes/tick {:.1} | edge-traversals/tick {:.0} | \
         state ~{:.1} KiB | mean rate {:.4}",
        ticks as f64 / elapsed,
        total_spikes as f64 / ticks as f64,
        total_edge_traversals as f64 / ticks as f64,
        bytes as f64 / 1024.0,
        network.mean_rate_trace(),
    );
}

fn main() {
    bench(256, 20_000);
    bench(512, 20_000);
    // Determinism cross-check inside the bench run.
    let fingerprint = |seed: u64| {
        let mut network = Network::new(BrainConfig::default(), seed).unwrap();
        let mut rng = Rng::seed_from_u64(seed);
        for _ in 0..1000 {
            let currents: Vec<f32> = (0..network.num_neurons())
                .map(|_| if rng.next_f64() < 0.05 { 1.5 } else { 0.0 })
                .collect();
            network.push_input(&currents).unwrap();
            network.world_tick();
        }
        network.fingerprint().unwrap()
    };
    assert_eq!(fingerprint(1), fingerprint(1));
    assert_ne!(fingerprint(1), fingerprint(2));
    println!("determinism cross-check: ok");
}
