//! Greedy scheduler trace. See BENCHMARKS.md for the pre-ReFrame build.
#![allow(unexpected_cfgs)] // --cfg baseline targets the older scheduler API.
use inferrax::{
    Checkpoint,
    cli::parse_serve_args,
    scheduler::{Scheduler, SchedulerOptions},
};
use serde_json::json;
use std::{env, path::Path, time::Instant};
use tokenizers::Tokenizer;

const INPUT: usize = 6080;
const OUTPUT: usize = 64;
const REQUESTS: usize = 4;

fn prompt(tok: &Tokenizer, req: usize) -> Vec<u32> {
    let service = ["checkout", "shipping", "inventory", "billing"][req];
    let mut log = String::new();
    for i in 0..300 {
        let delay = 12 + (i * 37 + req * 19) % 80;
        let status = if (i + req).is_multiple_of(29) { 503 } else { 200 };
        log.push_str(&format!(
            "event={i} GET /{service}/orders/{} region={} status={status} duration={delay}ms\n",
            i + 1000, i % 3
        ));
    }
    let mut ids = tok.encode(log, false).unwrap().get_ids().to_vec();
    let task = format!(
        "\nReview the {service} log. Summarize the failures and recommend next steps \
         for the on-call engineer.\nReport:\n"
    );
    let task = tok.encode(task, false).unwrap();
    ids.truncate(INPUT - task.len());
    ids.extend_from_slice(task.get_ids());
    assert_eq!(ids.len(), INPUT);
    ids
}

fn main() -> Result<(), String> {
    let args = parse_serve_args(&env::args().skip(1).collect::<Vec<_>>())?;
    let dir = Path::new(&args.model);
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let prompts = (0..REQUESTS).map(|i| prompt(&tok, i)).collect::<Vec<_>>();
    // SAFETY: supply a trusted local checkpoint and keep the shards immutable.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_shared_cache_bytes(args.shared_cache_bytes);
    model.set_expert_cache_bytes(args.expert_cache_bytes)?;
    model.set_kv_cache(args.kv_cache);
    let opts = SchedulerOptions {
        max_sequences: args.max_sequences,
        token_budget: args.token_budget,
        max_model_len: Some(INPUT + OUTPUT),
        lookahead: 0,
        prefix_cache_entries: 0,
    };
    #[cfg(baseline)]
    let mut s = Scheduler::with_options(&model, None, opts)?;
    #[cfg(not(baseline))]
    let mut s = match args.reframe {
        Some(config) => Scheduler::with_reframe(&model, opts, config)?,
        None => Scheduler::with_options(&model, None, opts)?,
    };
    s.submit("warm", prompts[0][..512].to_vec(), 4)?;
    while !s.is_empty() {
        for event in s.tick()? {
            if let Some(e) = event.error {
                return Err(e);
            }
        }
    }
    let warm = model.expert_stats().unwrap();
    eprintln!("warm {warm:?}");
    let mut peak_metal = model.memory_stats().metal_allocated_bytes;
    let mut first = [0.0; REQUESTS];
    let mut last = [0.0; REQUESTS];
    let mut ids = vec![vec![]; REQUESTS];
    // All four requests arrive at t=0. Include queueing and synchronous returns.
    let start = Instant::now();
    for (i, p) in prompts.into_iter().enumerate() {
        s.submit(&i.to_string(), p, OUTPUT)?;
    }
    #[cfg(not(baseline))]
    let admission = s.reframe_stats();
    #[cfg(baseline)]
    let admission = ();
    eprintln!("admission {admission:?}");
    while !s.is_empty() {
        let events = s.tick()?;
        let t = start.elapsed().as_secs_f64();
        peak_metal = peak_metal.max(model.memory_stats().metal_allocated_bytes);
        for event in events {
            if let Some(e) = event.error {
                return Err(e);
            }
            let i: usize = event.id.parse().unwrap();
            if let Some(token) = event.token {
                if ids[i].is_empty() {
                    first[i] = t;
                    eprintln!("first {i} {t:.3}s");
                }
                last[i] = t;
                ids[i].push(token);
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let mem = model.memory_stats();
    let intervals: usize = ids.iter().map(|v| v.len().checked_sub(1).unwrap()).sum();
    let seconds: f64 = last.iter().zip(first).map(|(l, f)| l - f).sum();
    #[cfg(not(baseline))]
    let stats = s.reframe_stats();
    #[cfg(baseline)]
    let stats = ();
    let result = json!({
        "cc": args.max_sequences,
        "seconds": elapsed,
        "ttft_s": first,
        "last_s": last,
        // With four requests the nearest-rank p95 is the slowest TTFT.
        "p95_ttft_s": first.into_iter().reduce(f64::max).unwrap(),
        "tpot_ms": seconds * 1000.0 / intervals as f64,
        "ids": ids,
        "rss": mem.rss_peak_bytes,
        "footprint": mem.phys_footprint_peak_bytes,
        "metal": peak_metal,
        "warm_bytes": warm.resident_bytes,
        "admission": admission,
        "final": stats,
        "expert_read_bytes": model.expert_stats().unwrap().bytes_read - warm.bytes_read,
    });
    println!("{result}");
    Ok(())
}
