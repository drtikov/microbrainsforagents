//! `#![no_std]` numerical half of the MPPI sampler.
//!
//! These helpers are intentionally allocation-free and operate on caller-owned
//! slices so the real-time sampler can live in the TCB. The Python
//! `MPPISafetyFilter` uses the same definitions for parity tests.
//!
//! Fail-closed rules: non-finite costs are never selected, non-finite weights
//! contribute nothing, and an all-invalid input yields `None` / `0.0` rather
//! than a silently arbitrary sample.

/// Index of the lowest finite cost, or `None` when every cost is non-finite.
pub fn best_sample_index(costs: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &c) in costs.iter().enumerate() {
        if !c.is_finite() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) => {
                if c < costs[b] {
                    best = Some(i);
                }
            }
        }
    }
    best
}

/// Effective sample size `1 / sum(w_i^2)` for normalized weights.
///
/// Returns `0.0` for empty or all-zero weights so callers can detect a
/// degenerate distribution.
pub fn effective_sample_size(weights: &[f32]) -> f32 {
    let mut sum_sq = 0.0f32;
    for &w in weights {
        if w.is_finite() && w > 0.0 {
            sum_sq += w * w;
        }
    }
    if sum_sq > 0.0 {
        1.0 / sum_sq
    } else {
        0.0
    }
}

/// Weighted scalar mean `sum(w_i * x_i) / sum(w_i)`.
///
/// Non-finite samples or weights are ignored; returns `0.0` when no usable
/// term remains.
pub fn weighted_mean(samples: &[f32], weights: &[f32]) -> f32 {
    let n = samples.len().min(weights.len());
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..n {
        let (x, w) = (samples[i], weights[i]);
        if x.is_finite() && w.is_finite() && w > 0.0 {
            num += w * x;
            den += w;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// In-place exponentiated weights from costs (temperature > 0).
///
/// Costs are shifted by the minimum finite cost for numerical stability.
/// Non-finite costs get weight `0.0`; if no finite cost exists every weight is
/// set to `0.0`.
pub fn softmax_weights_inplace(costs: &mut [f32], temperature: f32) {
    if costs.is_empty() {
        return;
    }
    let temp = if temperature.is_finite() && temperature > 0.0 {
        temperature
    } else {
        1.0
    };
    let mut min_cost = f32::INFINITY;
    for &c in costs.iter() {
        if c.is_finite() && c < min_cost {
            min_cost = c;
        }
    }
    if !min_cost.is_finite() {
        for w in costs.iter_mut() {
            *w = 0.0;
        }
        return;
    }
    let mut total = 0.0f32;
    for c in costs.iter_mut() {
        if c.is_finite() {
            // `f32::exp` is unavailable in no_std; reuse the pure-core f64 kernel.
            let e = crate::math::exp_f64(-(((*c - min_cost) as f64) / (temp as f64))) as f32;
            *c = e;
            total += e;
        } else {
            *c = 0.0;
        }
    }
    if total > 0.0 {
        for w in costs.iter_mut() {
            *w /= total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_index_skips_nonfinite() {
        assert_eq!(
            best_sample_index(&[f32::NAN, 3.0, 1.0, f32::INFINITY]),
            Some(2)
        );
        assert_eq!(best_sample_index(&[f32::NAN, f32::INFINITY]), None);
        assert_eq!(best_sample_index(&[]), None);
    }

    #[test]
    fn softmax_weights_normalize_and_zero_invalid() {
        let mut costs = [1.0f32, 2.0, f32::NAN];
        softmax_weights_inplace(&mut costs, 1.0);
        assert!(costs[2] == 0.0);
        assert!((costs[0] + costs[1] - 1.0).abs() < 1e-6);
        assert!(costs[0] > costs[1]);
    }

    #[test]
    fn weighted_mean_and_ess() {
        let w = [0.5f32, 0.5];
        assert!((weighted_mean(&[2.0, 4.0], &w) - 3.0).abs() < 1e-6);
        assert!((effective_sample_size(&w) - 2.0).abs() < 1e-6);
        assert_eq!(weighted_mean(&[], &[]), 0.0);
        assert_eq!(effective_sample_size(&[0.0, 0.0]), 0.0);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// The selected sample has the minimum cost among all finite samples.
    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_best_sample_index_is_minimal() {
        let c0: f32 = kani::any();
        let c1: f32 = kani::any();
        let c2: f32 = kani::any();
        let costs = [c0, c1, c2];
        match best_sample_index(&costs) {
            Some(i) => {
                let chosen = costs[i];
                assert!(chosen.is_finite());
                let mut j = 0;
                while j < costs.len() {
                    if costs[j].is_finite() {
                        assert!(chosen <= costs[j]);
                    }
                    j += 1;
                }
            }
            None => {
                let mut j = 0;
                while j < costs.len() {
                    assert!(!costs[j].is_finite());
                    j += 1;
                }
            }
        }

        kani::cover!(c0.is_finite(), "goal_30_1");
        kani::cover!(
            !c0.is_finite() && !c1.is_finite() && !c2.is_finite(),
            "goal_30_2"
        );
    }
}
