//! End-to-end correctness test: the compiled graph engine must produce the same
//! logits as the imperative reference, token for token. This is what lets us trust
//! the fusion + memory-planning passes - if a buffer were reused too early or a
//! fused kernel diverged, the argmax stream would drift.
//!
//! Skips automatically when no model is present so `cargo test` stays green in CI.
//! Point it at a model with: IGNIS_TEST_MODEL=models/qwen2.5-0.5b-instruct-q8_0.gguf

use ignis::compiler;
use ignis::gguf::Gguf;
use ignis::model::{Model, State};
use ignis::runtime::GraphRuntime;
use ignis::sampler::Sampler;
use ignis::tokenizer::Tokenizer;

fn model_path() -> Option<String> {
    if let Ok(p) = std::env::var("IGNIS_TEST_MODEL") {
        return Some(p);
    }
    for p in [
        "models/qwen2.5-0.5b-instruct-q8_0.gguf",
        "models/qwen2.5-0.5b-instruct-q4_0.gguf",
        "models/qwen2.5-0.5b-instruct-fp16.gguf",
    ] {
        if std::path::Path::new(p).exists() {
            return Some(p.to_string());
        }
    }
    None
}

#[test]
fn graph_matches_imperative() {
    let Some(path) = model_path() else {
        eprintln!("no model found; skipping parity test");
        return;
    };

    let g = Gguf::open(&path).expect("open model");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let model = Model::load(&g).expect("model");

    let prompt = tok.encode_chat("You are a helpful assistant.", "Name three primary colors.");
    let n_new = 24;
    let cap = prompt.len() + n_new + 1;

    // Reference: imperative engine, greedy.
    let imp_tokens = {
        let mut st = State::new(&model.cfg, cap);
        let mut s = Sampler::greedy();
        run_greedy(
            |t, p| model.forward(&mut st, t, p).to_vec(),
            &prompt,
            n_new,
            &mut s,
        )
    };

    // Candidate: compiled graph engine, greedy.
    let plan = compiler::compile(&model.build_graph());
    // The compiler must actually do something.
    assert!(plan.stats.fused_rmsnorm > 0, "no RMSNorm fused");
    assert!(plan.stats.fused_swiglu > 0, "no SwiGLU fused");
    assert!(
        plan.stats.planned_bytes < plan.stats.naive_bytes,
        "memory planner saved nothing"
    );

    let graph_tokens = {
        let mut rt = GraphRuntime::new(&model, &plan, cap);
        let mut s = Sampler::greedy();
        run_greedy(|t, p| rt.forward(t, p).to_vec(), &prompt, n_new, &mut s)
    };

    assert_eq!(
        imp_tokens, graph_tokens,
        "graph engine diverged from imperative reference"
    );
    assert!(!graph_tokens.is_empty(), "no tokens generated");

    // Also verify the raw logits match closely on the first decode step.
    let (l_imp, l_graph) = {
        let mut st = State::new(&model.cfg, cap);
        let mut rt = GraphRuntime::new(&model, &plan, cap);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            a = model.forward(&mut st, t, i).to_vec();
            b = rt.forward(t, i).to_vec();
        }
        (a, b)
    };
    let max_abs = l_imp
        .iter()
        .zip(&l_graph)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs < 1e-2, "logit mismatch: max |d| = {max_abs}");
}

fn run_greedy(
    mut forward: impl FnMut(u32, usize) -> Vec<f32>,
    prompt: &[u32],
    n_new: usize,
    sampler: &mut Sampler,
) -> Vec<u32> {
    let mut last = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        last = forward(t, i);
    }
    let mut cur = sampler.sample(&last);
    let mut out = Vec::new();
    for step in 0..n_new {
        out.push(cur);
        let logits = forward(cur, prompt.len() + step);
        cur = sampler.sample(&logits);
    }
    out
}
