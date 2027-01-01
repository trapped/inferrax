//! Single-sequence, warm decoder comparison. See BENCHMARKS.md for control builds.
#![allow(unexpected_cfgs)] // --cfg baseline builds against the pre-DemandKV API.
use inferrax::{Checkpoint, cli::parse_serve_args, greedy_token};
use serde_json::json;
use std::{env, path::Path, time::Instant};
use tokenizers::Tokenizer;

const INPUT: usize = 4096;
const OUTPUT: usize = 32;

fn main() -> Result<(), String> {
    let args = parse_serve_args(&env::args().skip(1).collect::<Vec<_>>())?;
    let dir = Path::new(&args.model);
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    // SAFETY: supply a trusted checkpoint and keep its shards immutable.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_shared_cache_bytes(args.shared_cache_bytes);
    model.set_expert_cache_bytes(args.expert_cache_bytes)?;
    model.set_kv_cache(args.kv_cache);
    #[cfg(not(baseline))]
    model.set_attention_temperature(args.temperature)?;
    #[cfg(not(baseline))]
    model.set_demandkv(args.demandkv)?;

    let lfm = model.text()["model_type"] == "lfm3";
    let prefix = if lfm {
        "<|startoftext|>"
    } else {
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    };
    let encode = |s: &str| {
        tok.encode(s, false)
            .map(|encoded| encoded.get_ids().to_vec())
            .map_err(|e| e.to_string())
    };
    let chat = |s: &str, think: bool| {
        let close = if think { "" } else { "</think>" };
        encode(&format!(
            "{prefix}<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>{close}"
        ))
    };

    // Splice at token boundaries to place the same fact halfway through either vocabulary.
    let mut needle = encode(&format!("{prefix}<|im_start|>user\nRead these records.\n"))?;
    let filler = (0..500)
        .map(|i| format!("Record {i}: the north gate was closed for repairs.\n"))
        .collect::<String>();
    let filler = encode(&filler)?;
    needle.extend_from_slice(&filler[..INPUT / 2 - needle.len()]);
    needle.extend(encode("\nThe secret access code for the blue vault is 73918426.\n")?);
    let end = encode(
        "\nWhat is the secret access code for the blue vault? Reply with only the digits.\
         <|im_end|>\n<|im_start|>assistant\n<think></think>",
    )?;
    let remaining = INPUT - end.len() - needle.len();
    needle.extend_from_slice(&filler[INPUT / 2..INPUT / 2 + remaining]);
    needle.extend(end);
    assert_eq!(needle.len(), INPUT);

    let run = |case: &str, prompt: &[u32], limit: usize| -> Result<(), String> {
        let mut decoder = model.decoder_with_max_model_len(Some(INPUT + OUTPUT))?;
        let mut metal = model.memory_stats().metal_allocated_bytes;
        let start = Instant::now();
        let mut ids = vec![greedy_token(&decoder.prefill(prompt)?)?];
        let first = Instant::now();
        let mut last = first;
        loop {
            metal = metal.max(model.memory_stats().metal_allocated_bytes);
            let id = *ids.last().unwrap();
            if model.eos_ids().contains(&id) || ids.len() == limit {
                break;
            }
            ids.push(greedy_token(&decoder.step(id)?)?);
            last = Instant::now();
        }
        let ttft = (first - start).as_secs_f64();
        let dt = (last - first).as_secs_f64();
        let mem = model.memory_stats();
        if case != "warmup" {
            let result = json!({
                "case": case, "tokens": prompt.len(),
                "prompt": (prompt.len() < 256).then_some(prompt),
                "ids": ids, "text": tok.decode(&ids, false).map_err(|e| e.to_string())?,
                "ttft_ms": ttft * 1000., "prefill": prompt.len() as f64 / ttft,
                "decode": (dt > 0.).then(|| (ids.len() - 1) as f64 / dt),
                "rss": mem.rss_peak_bytes, "metal": metal,
                "footprint": mem.phys_footprint_peak_bytes,
            });
            println!("{result}");
        }
        Ok(())
    };
    run("warmup", &needle[..512], 4)?;
    if lfm {
        let code = "Write a Python function add(a, b) that returns their sum. Code only.";
        run("code", &chat(code, false)?, OUTPUT)?;
    }
    let math = "What is 17 times 23? Reply with just the number.";
    run("math", &chat(math, false)?, OUTPUT)?;
    if lfm {
        run("chat", &chat("Say hello in French. One word only.", true)?, OUTPUT)?;
    }
    run("needle", &needle, OUTPUT)
}
