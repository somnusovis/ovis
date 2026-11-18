//! Recoverable, fixed-seed RNG: xoshiro256++ seeded through SplitMix64.
//!
//! The execution plan suggests the ChaCha family "for example"; the build
//! hosts are offline and crates.io is unreachable, so this is a std-only
//! implementation instead.  The requirements that actually matter to the
//! experiments are met: a fixed seed reproduces the exact stream, the state
//! is four u64 words that checkpoint losslessly, and the quality of
//! xoshiro256++ (Blackman & Vigna, 2019) is far beyond what these studies
//! need.  It is not a cryptographic primitive and is not used as one.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    pub fn seed_from_u64(seed: u64) -> Rng {
        let mut splitmix = SplitMix64 { state: seed };
        Rng {
            state: [
                splitmix.next(),
                splitmix.next(),
                splitmix.next(),
                splitmix.next(),
            ],
        }
    }

    pub fn from_state(state: [u64; 4]) -> Rng {
        Rng { state }
    }

    pub fn state(&self) -> [u64; 4] {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 bits of entropy.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in `[0, upper)`; rejection-sampled, no modulo bias.
    pub fn next_bounded(&mut self, upper: u64) -> u64 {
        assert!(upper > 0, "next_bounded requires a positive bound");
        let threshold = u64::MAX - (u64::MAX % upper);
        loop {
            let candidate = self.next_u64();
            if candidate < threshold {
                return candidate % upper;
            }
        }
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_reproduces_stream() {
        let mut a = Rng::seed_from_u64(20261024);
        let mut b = Rng::seed_from_u64(20261024);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_differ() {
        let mut a = Rng::seed_from_u64(1);
        let mut b = Rng::seed_from_u64(2);
        let mut differ = false;
        for _ in 0..100 {
            differ |= a.next_u64() != b.next_u64();
        }
        assert!(differ);
    }

    #[test]
    fn state_roundtrip_continues_stream() {
        let mut a = Rng::seed_from_u64(9);
        for _ in 0..10 {
            a.next_u64();
        }
        let snapshot = a.state();
        let mut b = Rng::from_state(snapshot);
        for _ in 0..50 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn f64_stays_in_unit_range() {
        let mut rng = Rng::seed_from_u64(4);
        for _ in 0..100_000 {
            let value = rng.next_f64();
            assert!((0.0..1.0).contains(&value));
        }
    }

    #[test]
    fn bounded_is_unbiased_and_in_range() {
        let mut rng = Rng::seed_from_u64(5);
        let mut counts = [0u64; 3];
        for _ in 0..30_000 {
            let value = rng.next_bounded(3);
            counts[value as usize] += 1;
        }
        for count in counts {
            assert!(count > 9000 && count < 11000, "counts {counts:?}");
        }
        assert_eq!(rng.next_bounded(1), 0);
    }
}
