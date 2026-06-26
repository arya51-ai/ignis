use ignis::compiler;
use ignis::gguf::{Gguf, Value};
use ignis::model::{Config, Model, State};
use ignis::runtime::GraphRuntime;
use ignis::sampler::Sampler;
use ignis::tensor::ggml_type_name;
use ignis::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

const DEFAULT_SYSTEM: &str = "You are a helpful assistant.";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let rest = &args[args.len().min(2)..];
    let result = match cmd {
        "info" => cmd_info(rest),
        "run" => cmd_run(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" | "help" | "" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

const USAGE: &str = "\
ignis - a from-scratch LLM inference engine with a tensor-graph compiler

usage:
  ignis run   -m <model.gguf> [-p <prompt>] [options]
  ignis info  <model.gguf>
  ignis bench -m <model.gguf> [-n <tokens>]

run options:
  -m, --model <path>     GGUF model file (required)
  -p, --prompt <text>    user prompt
  -n, --max <n>          max new tokens (default 256)
  -s, --system <text>    system prompt (default: helpful assistant)
      --raw              raw completion mode (no chat template)
      --engine <e>       'graph' (compiled, default) or 'imperative'
  -t, --temp <f>         sampling temperature (0 = greedy, default 0)
      --top-k <n>        top-k filter (default 40 when sampling)
      --top-p <f>        nucleus filter (default 0.95 when sampling)
      --seed <n>         RNG seed (default 1234)";

// ---- argument parsing ----

struct Args {
    map: std::collections::HashMap<String, String>,
    flags: std::collections::HashSet<String>,
    positional: Vec<String>,
}

fn parse_args(rest: &[String], bool_flags: &[&str]) -> Args {
    let mut map = std::collections::HashMap::new();
    let mut flags = std::collections::HashSet::new();
    let mut positional = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        if let Some(key) = a.strip_prefix("--").or_else(|| a.strip_prefix('-')) {
            if bool_flags.contains(&key) {
                flags.insert(key.to_string());
                i += 1;
            } else if i + 1 < rest.len() {
                map.insert(key.to_string(), rest[i + 1].clone());
                i += 2;
            } else {
                flags.insert(key.to_string());
                i += 1;
            }
        } else {
            positional.push(a.clone());
            i += 1;
        }
    }
    Args { map, flags, positional }
}

impl Args {
    fn get(&self, keys: &[&str]) -> Option<&str> {
        keys.iter().find_map(|k| self.map.get(*k).map(|s| s.as_str()))
    }
    fn flag(&self, keys: &[&str]) -> bool {
        keys.iter().any(|k| self.flags.contains(*k))
    }
}

// ---- a uniform interface over the two engines ----

trait Engine {
    fn forward(&mut self, token: u32, pos: usize) -> &[f32];
    fn capacity(&self) -> usize;
}

impl Engine for GraphRuntime<'_> {
    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        GraphRuntime::forward(self, token, pos)
    }
    fn capacity(&self) -> usize {
        GraphRuntime::capacity(self)
    }
}

struct Imperative<'a> {
    model: &'a Model<'a>,
    state: State,
}

impl Engine for Imperative<'_> {
    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        self.model.forward(&mut self.state, token, pos)
    }
    fn capacity(&self) -> usize {
        self.state.capacity()
    }
}

/// Prefill the prompt and stream the decoded continuation to stdout.
/// Returns (tokens generated, prefill seconds, decode seconds).
fn generate(
    engine: &mut dyn Engine,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
    stream: bool,
) -> (usize, f64, f64) {
    let prefill = Instant::now();
    let mut last = Vec::new();
    for (i, &t) in prompt_ids.iter().enumerate() {
        let logits = engine.forward(t, i);
        if i == prompt_ids.len() - 1 {
            last = logits.to_vec();
        }
    }
    let prefill_s = prefill.elapsed().as_secs_f64();

    let mut decoder = tok.stream_decoder();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut cur = sampler.sample(&last);
    let gen = Instant::now();
    let mut n = 0;
    for step in 0..max_new {
        if tok.is_eos(cur) {
            break;
        }
        if stream {
            let _ = out.write_all(decoder.push(cur).as_bytes());
            let _ = out.flush();
        }
        n += 1;
        let pos = prompt_ids.len() + step;
        if pos + 1 >= engine.capacity() {
            break;
        }
        let logits = engine.forward(cur, pos);
        cur = sampler.sample(logits);
    }
    if stream {
        let _ = out.write_all(decoder.flush().as_bytes());
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }
    (n, prefill_s, gen.elapsed().as_secs_f64())
}

// ---- commands ----

fn cmd_run(rest: &[String]) -> Result<(), String> {
    let args = parse_args(rest, &["raw"]);
    let model_path = args
        .get(&["m", "model"])
        .or_else(|| args.positional.first().map(|s| s.as_str()))
        .ok_or("run needs -m <model.gguf>")?;
    let max_new: usize = args.get(&["n", "max"]).unwrap_or("256").parse().map_err(|_| "bad --max")?;
    let temp: f32 = args.get(&["t", "temp"]).unwrap_or("0").parse().map_err(|_| "bad --temp")?;
    let top_k: usize = args.get(&["top-k"]).unwrap_or("40").parse().map_err(|_| "bad --top-k")?;
    let top_p: f32 = args.get(&["top-p"]).unwrap_or("0.95").parse().map_err(|_| "bad --top-p")?;
    let seed: u64 = args.get(&["seed"]).unwrap_or("1234").parse().map_err(|_| "bad --seed")?;
    let system = args.get(&["s", "system"]).unwrap_or(DEFAULT_SYSTEM);
    let engine_kind = args.get(&["engine"]).unwrap_or("graph");
    let raw = args.flag(&["raw"]);
    let prompt = args
        .get(&["p", "prompt"])
        .unwrap_or("Give me a short, vivid description of a thunderstorm over the ocean.");

    let load = Instant::now();
    let g = Gguf::open(model_path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let model = Model::load(&g)?;
    eprintln!(
        "loaded {} ({} layers, vocab {}) in {:.2}s",
        g.architecture(),
        model.cfg.n_layer,
        model.cfg.vocab,
        load.elapsed().as_secs_f64()
    );

    let prompt_ids = if raw {
        tok.encode_completion(prompt)
    } else {
        tok.encode_chat(system, prompt)
    };
    if prompt_ids.is_empty() {
        return Err("prompt tokenized to nothing".into());
    }
    let cap = (prompt_ids.len() + max_new + 1).min(model.cfg.ctx);

    let mut sampler = if temp <= 0.0 {
        Sampler::greedy()
    } else {
        Sampler::new(temp, top_k, top_p, seed)
    };

    let (n, prefill_s, gen_s) = match engine_kind {
        "imperative" => {
            let mut eng = Imperative {
                model: &model,
                state: State::new(&model.cfg, cap),
            };
            generate(&mut eng, &tok, &prompt_ids, max_new, &mut sampler, true)
        }
        "graph" => {
            let plan = compiler::compile(&model.build_graph());
            eprintln!("{}", plan.stats.report());
            let mut eng = GraphRuntime::new(&model, &plan, cap);
            generate(&mut eng, &tok, &prompt_ids, max_new, &mut sampler, true)
        }
        other => return Err(format!("unknown engine '{other}' (want graph|imperative)")),
    };

    eprintln!(
        "[{} prompt tok in {:.2}s ({:.1} tok/s) | {} gen tok in {:.2}s ({:.1} tok/s)]",
        prompt_ids.len(),
        prefill_s,
        prompt_ids.len() as f64 / prefill_s.max(1e-9),
        n,
        gen_s,
        n as f64 / gen_s.max(1e-9),
    );
    Ok(())
}

fn cmd_bench(rest: &[String]) -> Result<(), String> {
    let args = parse_args(rest, &[]);
    let model_path = args
        .get(&["m", "model"])
        .or_else(|| args.positional.first().map(|s| s.as_str()))
        .ok_or("bench needs -m <model.gguf>")?;
    let n: usize = args.get(&["n", "max"]).unwrap_or("64").parse().map_err(|_| "bad -n")?;

    let g = Gguf::open(model_path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let model = Model::load(&g)?;
    let prompt_ids = tok.encode_chat(DEFAULT_SYSTEM, "Tell me about the planet Mars.");
    let cap = prompt_ids.len() + n + 1;

    println!("model   {model_path}");
    println!("decode  {n} tokens, greedy\n");
    println!("{:<12} {:>14} {:>14}", "engine", "prefill tok/s", "decode tok/s");

    // Compiled graph engine.
    let plan = compiler::compile(&model.build_graph());
    {
        let mut eng = GraphRuntime::new(&model, &plan, cap);
        let mut s = Sampler::greedy();
        let (gn, pf, gen) = generate(&mut eng, &tok, &prompt_ids, n, &mut s, false);
        println!(
            "{:<12} {:>14.1} {:>14.1}",
            "graph",
            prompt_ids.len() as f64 / pf.max(1e-9),
            gn as f64 / gen.max(1e-9)
        );
    }
    // Imperative reference engine.
    {
        let mut eng = Imperative { model: &model, state: State::new(&model.cfg, cap) };
        let mut s = Sampler::greedy();
        let (gn, pf, gen) = generate(&mut eng, &tok, &prompt_ids, n, &mut s, false);
        println!(
            "{:<12} {:>14.1} {:>14.1}",
            "imperative",
            prompt_ids.len() as f64 / pf.max(1e-9),
            gn as f64 / gen.max(1e-9)
        );
    }

    println!("\n{}", plan.stats.report());
    Ok(())
}

fn cmd_info(rest: &[String]) -> Result<(), String> {
    let path = rest.first().ok_or("usage: ignis info <model.gguf>")?;
    let g = Gguf::open(path)?;

    println!("file      {path}");
    println!("gguf      v{}", g.version);
    println!("arch      {}", g.architecture());
    if let Some(name) = g.get_str("general.name") {
        println!("name      {name}");
    }
    if let Ok(cfg) = Config::from_gguf(&g) {
        println!("\n-- config --");
        println!(
            "  n_embd {}  n_layer {}  n_head {}  n_kv {}  head_dim {}",
            cfg.n_embd, cfg.n_layer, cfg.n_head, cfg.n_kv, cfg.head_dim
        );
        println!(
            "  n_ff {}  vocab {}  ctx {}  rope_theta {}  eps {}",
            cfg.n_ff, cfg.vocab, cfg.ctx, cfg.rope_theta, cfg.eps
        );
    }
    let mut hist: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &g.tensors {
        *hist.entry(ggml_type_name(t.ggml_type)).or_default() += 1;
    }
    println!("\n-- {} tensors --", g.tensors.len());
    for (ty, c) in &hist {
        println!("  {ty:<6} x {c}");
    }
    if let Some(toks) = g.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
        println!("  vocab strings: {}", toks.len());
    }
    Ok(())
}
