//! Lossless speculative decoding core (pure logic, no model or GPU access).
//!
//! The draft model proposes K tokens. The target model checks all K draft
//! tokens plus one extra position in a single verify pass. A draft token is
//! accepted with probability `min(1, p_target / p_draft)`; on the first reject
//! the replacement token is drawn from the residual distribution
//! `max(0, p_target - p_draft)`. This keeps the output distribution identical
//! to the standalone target model.

/// Configuration for speculative decoding.
#[derive(Clone, Debug)]
pub struct SpecConfig {
    /// Number of draft tokens per run (lookahead K).
    pub k: usize,
    /// Adjust `k` from the recent accept rate.
    pub adaptive: bool,
    /// Smallest allowed K.
    pub min_k: usize,
    /// Largest allowed K.
    pub max_k: usize,
    /// K to drop to when the accept rate falls under the floor.
    pub drop_to_k: usize,
    /// Accept-rate floor. The PDF floor is 0.45 and the clamp is [2, 6].
    pub accept_floor: f32,
    /// Seed for the deterministic RNG.
    pub seed: u64,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            k: 5,
            adaptive: true,
            min_k: 2,
            max_k: 6,
            drop_to_k: 2,
            accept_floor: 0.45,
            seed: 0,
        }
    }
}

/// Deterministic xorshift64* RNG.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // xorshift64* needs a non-zero state.
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Update `k` from the recent accept rate.
///
/// If `adaptive`: rate below `accept_floor` (PDF floor 0.45, default) drops K
/// to `drop_to_k`; rate above 0.75 raises K by one up to `max_k`; otherwise K
/// is lifted to `min_k` if it is lower. K is always clamped inside
/// `[min_k, max_k]` (default clamp [2, 6]).
pub fn adapt_k(cfg: &mut SpecConfig, recent_accept_rate: f32) {
    if cfg.adaptive {
        if recent_accept_rate < cfg.accept_floor {
            cfg.k = cfg.drop_to_k;
        } else if recent_accept_rate > 0.75 {
            cfg.k = (cfg.k + 1).min(cfg.max_k);
        } else if cfg.k < cfg.min_k {
            cfg.k = cfg.min_k;
        }
    }
    cfg.k = cfg.k.clamp(cfg.min_k, cfg.max_k);
}

/// Result of one rejection-sampling test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectOutcome {
    /// The draft token is accepted.
    Accept,
    /// The draft token is rejected. The payload is the rejected draft token;
    /// the caller replaces it with `sample_residual` from the residual CDF.
    Resample(u32),
}

/// Test one drafted token against the target probability.
///
/// Accept when `rng.next_f32() <= min(1.0, target_p / draft_p)` (FP32). A
/// non-positive `draft_p` never accepts, even when `target_p > 0`.
pub fn rejection_step(
    draft_tok: u32,
    draft_p: f32,
    target_p: f32,
    rng: &mut Rng,
) -> RejectOutcome {
    if draft_p <= 0.0 {
        return RejectOutcome::Resample(draft_tok);
    }
    let ratio = if target_p <= 0.0 {
        0.0
    } else {
        (target_p / draft_p).min(1.0)
    };
    if rng.next_f32() <= ratio {
        RejectOutcome::Accept
    } else {
        RejectOutcome::Resample(draft_tok)
    }
}

/// Draw a token index from a (not necessarily normalised) non-negative weight
/// vector. Negative entries count as zero. Returns 0 when all entries are zero.
pub fn sample_residual(residual: &[f32], rng: &mut Rng) -> u32 {
    let total: f32 = residual.iter().map(|&w| w.max(0.0)).sum();
    if residual.is_empty() || total <= 0.0 {
        return 0;
    }
    let threshold = rng.next_f32() * total;
    let mut acc = 0.0f32;
    for (i, &w) in residual.iter().enumerate() {
        let w = w.max(0.0);
        if w <= 0.0 {
            continue;
        }
        acc += w;
        if threshold < acc {
            return i as u32;
        }
    }
    // Floating-point rounding: return the last positive entry.
    residual
        .iter()
        .rposition(|&w| w > 0.0)
        .map(|i| i as u32)
        .unwrap_or(0)
}

/// Residual weights `max(0, target - draft)`. Falls back to `target` when the
/// residual sums to zero.
fn residual_weights(target: &[f32], draft: &[f32]) -> Vec<f32> {
    let len = target.len().max(draft.len());
    let mut out = Vec::with_capacity(len);
    let mut sum = 0.0f32;
    for i in 0..len {
        let t = target.get(i).copied().unwrap_or(0.0);
        let d = draft.get(i).copied().unwrap_or(0.0);
        let w = (t - d).max(0.0);
        sum += w;
        out.push(w);
    }
    if sum <= 0.0 {
        return target.to_vec();
    }
    out
}

/// A draft model that proposes tokens with their draft probability vectors.
pub trait DraftLike {
    /// Return one or more `(token, probability distribution)` proposals.
    fn draft_step(&mut self) -> Vec<(u32, Vec<f32>)>;
}

/// A target model that can score several positions in one pass.
pub trait TargetLike {
    /// Return a probability vector for each of `tokens.len() + 1` positions.
    fn verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>>;
}

/// Output of one speculative run.
#[derive(Clone, Debug)]
pub struct SpecResult {
    /// Accepted draft tokens plus the replacement or extra target token.
    pub tokens: Vec<u32>,
    /// Accepted draft tokens divided by the number of draft tokens.
    pub accept_rate: f32,
    /// Target verify passes used. Always 1 per run.
    pub target_passes: usize,
}

/// Run one speculative decode step: K draft tokens, one target verify pass.
///
/// Draft tokens are checked in order. On the first reject, a token is drawn
/// from the residual distribution and the run stops. If all K draft tokens are
/// accepted, the extra target token (position K) is appended. `adapt_k` is
/// updated from the accept ratio of this run.
pub fn speculative_decode<D: DraftLike, T: TargetLike>(
    draft: &mut D,
    target: &mut T,
    cfg: &mut SpecConfig,
    rng: &mut Rng,
) -> SpecResult {
    let mut proposals: Vec<(u32, Vec<f32>)> = Vec::with_capacity(cfg.k);
    while proposals.len() < cfg.k {
        let batch = draft.draft_step();
        if batch.is_empty() {
            break;
        }
        for item in batch {
            proposals.push(item);
            if proposals.len() == cfg.k {
                break;
            }
        }
    }
    let draft_tokens: Vec<u32> = proposals.iter().map(|(t, _)| *t).collect();
    let target_dists = target.verify(&draft_tokens);
    let target_passes = 1;

    let mut tokens = Vec::with_capacity(proposals.len() + 1);
    let mut accepted = 0usize;

    for (i, (draft_tok, draft_dist)) in proposals.iter().enumerate() {
        let target_dist: &[f32] = target_dists.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let draft_p = draft_dist.get(*draft_tok as usize).copied().unwrap_or(0.0);
        let target_p = target_dist.get(*draft_tok as usize).copied().unwrap_or(0.0);
        match rejection_step(*draft_tok, draft_p, target_p, rng) {
            RejectOutcome::Accept => {
                tokens.push(*draft_tok);
                accepted += 1;
            }
            RejectOutcome::Resample(_) => {
                let residual = residual_weights(target_dist, draft_dist);
                tokens.push(sample_residual(&residual, rng));
                break;
            }
        }
    }

    if accepted == proposals.len() {
        // Full accept: take the extra target token at position K.
        if let Some(extra_dist) = target_dists.get(proposals.len()) {
            if !extra_dist.is_empty() {
                tokens.push(sample_residual(extra_dist, rng));
            }
        }
    }

    let accept_rate = if proposals.is_empty() {
        0.0
    } else {
        accepted as f32 / proposals.len() as f32
    };
    adapt_k(cfg, accept_rate);

    SpecResult {
        tokens,
        accept_rate,
        target_passes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 8;

    fn one_hot(i: u32) -> Vec<f32> {
        let mut v = vec![0.0; VOCAB];
        v[i as usize] = 1.0;
        v
    }

    /// Toy target whose greedy next token is 1, then last + 1 (mod VOCAB).
    struct ToyTarget;

    impl TargetLike for ToyTarget {
        fn verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            let mut out = Vec::with_capacity(tokens.len() + 1);
            for i in 0..=tokens.len() {
                let next = if i == 0 {
                    1
                } else {
                    (tokens[i - 1] + 1) % VOCAB as u32
                };
                out.push(one_hot(next));
            }
            out
        }
    }

    /// Toy draft that proposes 1, 2, 3, ... with a one-hot distribution.
    struct ToyDraft {
        next: u32,
    }

    impl DraftLike for ToyDraft {
        fn draft_step(&mut self) -> Vec<(u32, Vec<f32>)> {
            let tok = self.next;
            self.next = (self.next + 1) % VOCAB as u32;
            vec![(tok, one_hot(tok))]
        }
    }

    #[test]
    fn greedy_parity_with_identical_one_hot() {
        let mut cfg = SpecConfig::default();
        let mut rng = Rng::new(1);
        let mut draft = ToyDraft { next: 1 };
        let mut target = ToyTarget;
        let result = speculative_decode(&mut draft, &mut target, &mut cfg, &mut rng);

        // Plain greedy over the target alone for K + 1 tokens.
        let mut plain_greedy = Vec::new();
        let mut target_only = ToyTarget;
        for _ in 0..=SpecConfig::default().k {
            let dists = target_only.verify(&plain_greedy);
            let next_dist = &dists[plain_greedy.len()];
            let argmax = next_dist
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv {
                        (i, v)
                    } else {
                        (bi, bv)
                    }
                })
                .0 as u32;
            plain_greedy.push(argmax);
        }

        assert_eq!(result.tokens, plain_greedy);
        assert_eq!(result.tokens, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(result.target_passes, 1);
        assert_eq!(result.accept_rate, 1.0);
    }

    #[test]
    fn exact_ratio_08_vs_04() {
        let mut rng = Rng::new(42);
        let mut accepts = 0usize;
        let draws = 10_000usize;
        for _ in 0..draws {
            if rejection_step(7, 0.8, 0.4, &mut rng) == RejectOutcome::Accept {
                accepts += 1;
            }
        }
        let freq = accepts as f32 / draws as f32;
        assert!(
            (0.45..=0.55).contains(&freq),
            "accept frequency {freq} outside [0.45, 0.55]"
        );
    }

    #[test]
    fn zero_draft_p_never_accepts() {
        let mut rng = Rng::new(9);
        for _ in 0..1000 {
            assert_ne!(rejection_step(3, 0.0, 0.9, &mut rng), RejectOutcome::Accept);
            assert_ne!(rejection_step(3, -0.1, 0.9, &mut rng), RejectOutcome::Accept);
        }
    }

    #[test]
    fn adaptive_k_floor_raise_and_clamp() {
        let mut cfg = SpecConfig::default();
        assert_eq!(cfg.k, 5);
        assert_eq!(cfg.accept_floor, 0.45);
        assert_eq!((cfg.min_k, cfg.max_k), (2, 6));

        adapt_k(&mut cfg, 0.3);
        assert_eq!(cfg.k, 2);

        cfg.k = 5;
        adapt_k(&mut cfg, 0.9);
        assert_eq!(cfg.k, 6);
        adapt_k(&mut cfg, 0.9);
        assert_eq!(cfg.k, 6);

        for rate in [0.0, 0.2, 0.3, 0.44, 0.45, 0.6, 0.75, 0.76, 0.9, 1.0] {
            for _ in 0..10 {
                adapt_k(&mut cfg, rate);
                assert!((2..=6).contains(&cfg.k), "k={} left [2, 6]", cfg.k);
            }
        }
    }

    struct ConstDraft {
        tok: u32,
        dist: Vec<f32>,
    }

    impl DraftLike for ConstDraft {
        fn draft_step(&mut self) -> Vec<(u32, Vec<f32>)> {
            vec![(self.tok, self.dist.clone())]
        }
    }

    struct ConstTarget {
        dist: Vec<f32>,
    }

    impl TargetLike for ConstTarget {
        fn verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            vec![self.dist.clone(); tokens.len() + 1]
        }
    }

    fn run_seeded(seed: u64) -> Vec<u32> {
        let mut cfg = SpecConfig {
            adaptive: false,
            ..SpecConfig::default()
        };
        let mut rng = Rng::new(seed);
        // Draft and target differ, so accepts and residual draws both happen.
        let draft_dist = vec![0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let target_dist = vec![0.2, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut draft = ConstDraft {
            tok: 0,
            dist: draft_dist.clone(),
        };
        let mut target = ConstTarget { dist: target_dist };
        speculative_decode(&mut draft, &mut target, &mut cfg, &mut rng).tokens
    }

    #[test]
    fn determinism_same_seed_same_tokens() {
        for seed in [0u64, 1, 42, 1337] {
            let a = run_seeded(seed);
            let b = run_seeded(seed);
            assert_eq!(a, b, "seed {seed} gave different token lists");
            assert!(!a.is_empty());
        }
    }

    #[test]
    fn residual_single_nonzero_returns_that_index() {
        let mut rng = Rng::new(123);
        let residual = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        for _ in 0..1000 {
            assert_eq!(sample_residual(&residual, &mut rng), 3);
        }
    }
}
