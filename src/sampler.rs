//! Token sampling: greedy by default (deterministic, reproducible), with optional
//! temperature + top-k + top-p (nucleus) filtering. The RNG is a self-contained
//! xorshift so the crate stays dependency-free for randomness.

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    state: u64,
}

impl Sampler {
    /// Greedy decoding: always take the argmax. Fully deterministic.
    pub fn greedy() -> Self {
        Sampler {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            state: 0,
        }
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Sampler {
            temperature,
            top_k,
            top_p,
            state: seed | 1,
        }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64* -> [0, 1)
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f32) / ((1u64 << 53) as f32)
    }

    /// Choose the next token id from raw logits.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }

        // (id, logit) sorted by logit desc.
        let mut items: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, l / self.temperature))
            .collect();
        items.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if self.top_k > 0 && self.top_k < items.len() {
            items.truncate(self.top_k);
        }

        // Softmax over the survivors.
        let max = items[0].1;
        let mut sum = 0.0f32;
        for it in &mut items {
            it.1 = (it.1 - max).exp();
            sum += it.1;
        }
        for it in &mut items {
            it.1 /= sum;
        }

        // Nucleus: keep the smallest prefix whose cumulative prob >= top_p.
        if self.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = items.len();
            for (i, it) in items.iter().enumerate() {
                cum += it.1;
                if cum >= self.top_p {
                    cut = i + 1;
                    break;
                }
            }
            items.truncate(cut);
        }

        // Sample from the (renormalized) survivors.
        let total: f32 = items.iter().map(|it| it.1).sum();
        let mut r = self.next_f32() * total;
        for it in &items {
            r -= it.1;
            if r <= 0.0 {
                return it.0;
            }
        }
        items.last().map(|it| it.0).unwrap_or(0)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i as u32;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_max() {
        let logits = vec![0.1, 5.0, -2.0, 4.9];
        assert_eq!(Sampler::greedy().sample(&logits), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let logits = vec![0.1, 5.0, -2.0, 4.9];
        let mut s = Sampler::new(1.0, 1, 1.0, 42);
        assert_eq!(s.sample(&logits), 1);
    }
}
