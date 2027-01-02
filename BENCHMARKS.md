# inferrax Benchmarks

All numbers below were measured on Apple Silicon hardware using release builds, greedy decoding, and macOS Mach physical memory footprint (`task_vm_info.phys_footprint` / `/usr/bin/time -l peak memory footprint`), with no Python or MLX runtime inside `inferrax`.

## Test Hardware & Software

For M4 Max results, see [Wave 3 and Metal sparse decode](#wave-3-lfm3-and-metal-demandkv-on-m4-max), [earlier LFM3 and DemandKV](#lfm3-and-demandkv-on-m4-max) and the [ReFrame pressure trace](#reframe-on-m4-max). The primary comparison uses the setup below.

- **Machine**: Apple M5 Max (40-core GPU, 18-core CPU, 64 GiB unified memory)
- **OS / GPU**: macOS 27.3, Metal 4.1 (NAX `tensor_ops::matmul2d` enabled)
- **inferrax**: **`v0.1.1`** (and `v0.1.0` baseline for version-to-version deltas), Rust + native Metal Shading Language + Objective-C bridge
- **`mlx-rs`**: [`OminiX-ai/OminiX-MLX`](https://github.com/OminiX-ai/OminiX-MLX) (`qwen4-mlx` / `qwen3-5-35b-mlx`, Rust `mlx-rs` v1.2.0, release build, SSD PLE offload)
- **Apple MLX**: `mlx 0.32.5`, `mlx-vlm 0.8.3`, `mlx-lm 0.32.3.dev9`, `omlx 0.8.8`
- **LM Studio**: LM Studio `0.4.31` (`Splash 1.8.0` backend for Qwen4-35B-A3B, `oMLX 0.12.0` backend for Inkling-2-Mini & Mistral 5 95B-A7B)
- **llama.cpp**: `2.89.0` (commit `b4db4eb`, Apple Metal + AdvSIMD) - see [llama.cpp comparison](#llamacpp-comparison)

Reproduce short-prompt sweeps with [`benchmarks/compare.py`](benchmarks/compare.py) and KLD sweeps with [`examples/quant_kld.rs`](examples/quant_kld.rs).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-dark.png">
    <img src="docs/bench-qwen4-light.png" alt="Qwen4-35B-A3B benchmark comparison across Inferrax v0.1.1 (INT8 KV and FP16 KV), LM Studio Splash, Inferrax v0.1.0, Apple MLX, and mlx-rs." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-caps-dark.png">
    <img src="docs/bench-qwen4-caps-light.png" alt="Qwen4-35B-A3B bounded 4 GB and 8 GB expert cap benchmark comparison showing Inferrax v0.1.1 hit/miss GPU-I/O overlap and 16K outer prefill slab vs v0.1.0." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-inkling2-dark.png">
    <img src="docs/bench-inkling2-light.png" alt="Inkling-2-Mini benchmark comparison across Inferrax v0.1.1 + DFlash2 (FP16 and INT8 KV), Inferrax + native DSpark, LM Studio oMLX 0.12.0, and Apple MLX mlx_vlm." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-mistral5-dark.png">
    <img src="docs/bench-mistral5-light.png" alt="Mistral 5 95B-A7B bounded residency benchmark comparison across Inferrax v0.1.1, Apple MLX, and LM Studio." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/v011-engines-dark.png">
    <img src="docs/v011-engines-light.png" alt="Multi-engine benchmark comparison across inferrax v0.1.1, inferrax v0.1.0, mlx-rs (OminiX-MLX), Apple MLX 0.32.5, oMLX 0.8.8, and LM Studio across Qwen4-35B-A3B, Mistral 5 95B-A7B, and Qwen3.5-9B." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Inferrax vs Apple MLX Animated Benchmark Comparison" width="740">
  </picture>
</p>

---

## Wave 3 LFM3 and Metal DemandKV on M4 Max

Apple M4 Max, 14 CPU cores, 32 GPU cores, 36 GiB unified memory, macOS 27.2.1 (26B131), Rust 1.100.1, release builds. The measurements below use the Metal changes through `20c19b4`. The two additional short Q8 sweeps used the final release build after Clippy and test changes. Numbers in this section use process peak RSS and Metal allocations. These overlap and should not be added.

### LFM3 greedy generation

We ran `inferrax bench-decode MODEL PROMPT 64 --offline --no-draft` once for each of the [six raw Wave 3 prompts](benchmarks/lfm3_wave3.json), in separate processes with default KV settings. Inputs were 19, 20, 27, 29, 31 and 33 tokens. Each timing column gives the median of six measurements. Setup is excluded. Prefill counts input tokens and decode counts intervals after the first token. The left side of each arrow comes from the saved Wave 3 trials (`live` for quantized models and `ir.Eagle.0.plain` for BF16). This historical comparison includes run-to-run variation.

| LFM3-1.7B checkpoint | Prefill tok/s | Decode tok/s | TTFT ms | Metal GiB | Peak RSS GiB | Matching prompts | Output IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4-Plain | 41.8 → 500.6 | 35.9 → 144.8 | 668.1 → 57.6 | 1.484 → 1.484 | 2.940 → 2.463 | 6/6 | 384 |
| Q4-Spectral | 42.1 → 403.8 | 35.9 → 143.0 | 656.6 → 71.0 | 1.494 → 1.494 | 2.961 → 2.484 | 6/6 | 376 |
| Q8 | 41.4 → 332.0 | 35.2 → 122.3 | 675.1 → 81.2 | 2.167 → 2.167 | 3.967 → 3.648 | 6/6 | 332 |
| Wave2-Best BF16 | 481.2 → 600.3 | 87.4 → 88.3 | 62.4 → 45.5 | 3.361 → 3.361 | 3.535 → 3.358 | 6/6 | 332 |
| Wave2-Best + Draft-Eagle | 513.6 | 73.5 | 50.2 | 3.449 | 3.511 | 6/6 | 332 |

Memory comes from one separate `bench-batch MODEL 64 1 512 GENERAL0 --offline --no-draft` per model. The two Eagle probes replaced `--no-draft` with `--draft DRAFT --lookahead 2` using `LFM3-1.7B-Draft-Eagle`. The old build could not load this shared-head checkpoint.

All **1,424** plain output IDs matched the independent [NumPy FP64 reference](benchmarks/lfm3_reference.py) using the respective weights. We also matched the saved Temper Metal runs (`infer MODEL --token-ids IDS --max-tokens 64 --device metal --temperature 0 --json`). We appended 124900 to the Temper ID array only when it reported a stop. The FP64 check evaluates every prediction with a causal mask, including that stop. Before the fix, Wave2-Best matched 5/6 prompts.

The three affine checkpoints use group size 32 with FP16 scales and biases. Spectral has Q8 exceptions among Q4 matrices. The old vector dispatch required BF16 group-64 parameters, leaving these matrices on a generic path that unpacked codes individually. The SIMD kernel now unpacks eight codes per lane. A 32 × 32 tiled matrix kernel reuses weights across prompt rows with FP32 accumulation. The synthetic `mlx_affine_tiles_match_unpacked_fp64` test covers both bit widths, groups 32/64/128, FP16/BF16 parameters and partial tiles. Only group-32 FP16 was timed here.

Short Q8 prefill fell below 400 tok/s. Two additional sweeps gave 411.8 and 400.0 tok/s with identical IDs. Across all 18 Q8 runs the medians were 367.4 tok/s prefill, 124.1 tok/s decode and 70.8 ms TTFT.

For a longer prefill we repeated `general0` with a trailing space 27 times (514 tokens), using the same single-request flags and 64 output IDs. These are medians of three runs per model. The range includes the first process in each series.

| Checkpoint | Prefill tok/s | Prefill range | TTFT ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Q4-Plain | 1,835.5 | 1,777–1,844 | 280.0 | 142.2 |
| Q4-Spectral | 1,804.2 | 1,730–1,865 | 284.9 | 141.9 |
| Q8 | 1,736.2 | 1,658–1,792 | 296.1 | 121.5 |
| Wave2-Best | 1,932.8 | 809–2,024 | 266.0 | 87.5 |

**Eagle** matched plain generation on all 332 IDs. It accepted 73 of 500 verified proposals (14.6%). Across 326 decode intervals, plain took 3,727.9 ms (11.44 ms/interval) and Eagle took 4,377.2 ms (13.43 ms/interval), giving **0.85×** throughput. Enabling the shared-head draft added 0.088 GiB of live Metal allocations in the memory probe. That probe reported 20 accepted, 68 verified and zero replayed. Verification retains the six preceding convolution samples plus the trial values and taps in reusable storage. One cursor picks the accepted state across all layers. Proposal and verification costs still outweighed the saved steps.

### Wave2-Best code1, third output ID

After the 29-token prompt and outputs 360 and 374, the FP64 margin was **+0.01223968**, above the 0.001 near-tie threshold. Two precision issues affected this path. LFM3 used FP16 storage when FP32 KV was requested. The packed BF16 projection path also rounded intermediate activations. Keeping the BF16 weights and using FP32 activations, accumulation and requested KV storage restored the decision. Convolution and rotary formulas did not need changes.

| Run | Logit 288 | Logit 1858 | 288 minus 1858 |
| --- | ---: | ---: | ---: |
| Original | 22.8360710144 | 22.8453941345 | −0.00932312 |
| FP32 KV alone | 22.8209495544 | 22.8354072571 | −0.01445770 |
| Fixed | 22.8259162903 | 22.8136730194 | +0.01224327 |
| Temper | 22.8259353638 | 22.8136882782 | +0.01224709 |
| FP64 | 22.8259122777 | 22.8136725943 | +0.01223968 |

<details>
<summary>Maximum absolute activation error against FP64 by layer</summary>

We compared the 2,048 residual channels after each layer at the last input position. Temper supplied top-16 logits and taps from eight three-layer draft cache exports for the same prefix. The discrepancy was already visible at layer 0.

| Layer | Original | Fixed | Temper |
| ---: | ---: | ---: | ---: |
| 0 | 1.937e-05 | 3.779e-08 | 1.835e-07 |
| 1 | 2.417e-05 | 4.139e-08 | 1.181e-06 |
| 2 | 3.350e-04 | 6.737e-08 | 2.195e-07 |
| 3 | 2.811e-04 | 1.654e-07 | 2.186e-07 |
| 4 | 7.881e-04 | 2.855e-07 | 2.814e-07 |
| 5 | 3.160e-03 | 2.529e-07 | 6.133e-07 |
| 6 | 9.877e-04 | 2.489e-07 | 6.328e-07 |
| 7 | 9.076e-04 | 1.380e-06 | 1.797e-06 |
| 8 | 1.051e-03 | 5.018e-07 | 5.763e-07 |
| 9 | 3.219e-03 | 6.097e-07 | 2.219e-06 |
| 10 | 2.138e-03 | 5.717e-07 | 1.700e-06 |
| 11 | 1.623e-03 | 4.482e-07 | 3.394e-06 |
| 12 | 2.131e-03 | 1.356e-06 | 8.738e-07 |
| 13 | 4.044e-03 | 5.708e-07 | 1.193e-06 |
| 14 | 2.715e-03 | 2.413e-06 | 2.128e-06 |
| 15 | 2.748e-03 | 2.120e-06 | 1.918e-06 |
| 16 | 4.257e-03 | 3.414e-06 | 3.116e-06 |
| 17 | 4.752e-03 | 2.987e-06 | 2.012e-06 |
| 18 | 7.852e-03 | 1.495e-06 | 1.943e-06 |
| 19 | 1.288e-02 | 2.753e-06 | 2.730e-06 |
| 20 | 1.443e-02 | 3.348e-06 | 2.833e-06 |
| 21 | 1.565e-02 | 2.298e-06 | 3.265e-06 |
| 22 | 2.377e-02 | 3.332e-06 | 4.252e-06 |
| 23 | 7.035e-02 | 3.906e-06 | 7.593e-06 |

</details>

To rerun the six comparisons, set `LFM_MODEL` to one of the local single-file safetensors checkpoints and install NumPy. The script keeps prompt whitespace intact. The optional ignored regression below it requires Wave2-Best. Set `LFM_TRACE` to a writable file to save the 24 post-layer rows for `--trace` with the code1 prompt IDs followed by 360,374.

```bash
cargo build --release
python3 - <<'PY'
import json, os, subprocess, sys
model = os.environ["LFM_MODEL"]
def csv(ids):
    return ",".join(map(str, ids))
with open("benchmarks/lfm3_wave3.json") as f:
    prompts = json.load(f)
for name, text in prompts.items():
    r = json.loads(subprocess.check_output([
        "target/release/inferrax", "bench-decode", model, text, "64", "--offline", "--no-draft"
    ]))
    print(name, r["prefill_tok_s"], r["decode_tok_s"], r["ttft_ms"], flush=True)
    subprocess.run([sys.executable, "benchmarks/lfm3_reference.py", model,
                    csv(r["prompt_ids"]), "--continuation", csv(r["output_ids"])], check=True)
PY
# With LFM_MODEL set to Wave2-Best
cargo test --release --lib code1_trace -- --ignored --nocapture
```

### 4K DemandKV sparse decode

We ran [the trace](examples/demandkv_trace.rs) once per configuration at `4452871` and again with the Metal kernels. Each process warmed up with 512 tokens and up to four outputs, then ran short prompts and one 4,096-token needle in fresh decoders. Use `--model MODEL --kv-cache fp16 --shared-cache-mib 4096 --expert-cache-mib 0` for Wave2-Best, or 2048 and 4096 MiB respectively for Qwen4-35B-A3B-MLX-4bit. Sparse rows add `--demandkv --demandkv-budget 1024` with the default router and RAM backing. TTFT includes first selection and excludes setup. Metal is the largest live allocation sampled during that request. RSS is the process peak through that request.

| Model | Build | Budget | TTFT ms | Prefill tok/s | Decode tok/s | Metal GiB | RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave2-Best | Before | Off | 1,613 | 2,539 | 66.52 | 3.492 | 2.969 |
| Wave2-Best | Before | 1,024 | 1,541 | 2,657 | 30.62 | 3.425 | 2.876 |
| Wave2-Best | After | Off | 1,682 | 2,436 | 73.72 | 3.494 | 3.358 |
| Wave2-Best | After | 1,024 | 1,842 | 2,224 | 55.37 | 3.485 | 3.633 |
| Qwen4 | Before | Off | 6,589 | 622 | 11.41 | 6.609 | 5.035 |
| Qwen4 | Before | 1,024 | 8,114 | 505 | 7.44 | 6.408 | 5.620 |
| Qwen4 | After | Off | 5,276 | 776 | 9.34 | 6.609 | 5.002 |
| Qwen4 | After | 1,024 | 6,233 | 657 | 8.19 | 6.503 | 5.674 |

All eight runs returned **73918426** and the stop ID. LFM3 emitted `[26432,4286,1616,124900]`, Qwen4 emitted `[22,18,24,16,23,19,17,21,248046]`. Sparse and off also matched every output ID on the short cases (LFM3 code, math, chat and Qwen4 math). The needle has only three and eight timed decode intervals respectively. The dense controls varied between builds. Treat the observed sparse improvements (1.81× and 1.10×) as single observations. On the new build sparse decode still lagged off by 25% and 12%, respectively, and used more RSS.

Metal scores and pools default router sketches, gathers selected rows directly from mapped FP16 KV and computes attention with tail compensation. CPU page selection and synchronization remain. Calibrated routing uses CPU scores. Unsupported shapes or mappings retain a CPU fallback. On the synthetic 512-token residual test, the Metal output differed from FP64 **compensated sparse** attention by at most 7.06 × 10⁻⁷. Page selection is approximate. Equal greedy IDs on these traces do not imply dense logit equality.

---

## LFM3 and DemandKV on M4 Max

We ran the [single-sequence trace](examples/demandkv_trace.rs) on an Apple M4 Max (14 CPU cores, 32 GPU cores, 36 GiB unified memory), macOS 27.2.1, Rust 1.100.1, release mode. The controls were `d181f09` for LFM3 and `d606eae` for Qwen4. The DemandKV build was `db94d32`. All timed runs used FP16 KV, greedy decoding, no drafts, no prefix reuse and a 4,128-token context limit. DemandKV used RAM for cold storage and the default router.

Each benchmark process warmed the checkpoint with 512 input tokens and up to four output tokens. Each subsequent request used a fresh decoder. Time to first token (TTFT) starts at prefill and includes the first greedy selection. It excludes loading, tokenization and decoder construction. Prefill is input tokens divided by TTFT. Decode covers the intervals from the first to last ID, including any stop ID. The trace checks every logit for finiteness. RSS and physical footprint are process peaks through the row. Metal is the largest live allocation sampled before prefill and after each output ID in that request. It can miss temporary buffers. The memory columns overlap.

### LFM3 greedy parity

Both `LFM3-1.7B` (stock) and `LFM3-1.7B-Track1-Best` (Track1) contained BF16 weights. We passed identical input IDs to Temper 0.1.0 with `infer MODEL --raw --token-ids IDS --temperature 0 --max-tokens 32 --json`. The table counts matching IDs out of the IDs Temper returned. All four configurations per model gave the same result.

| Model | Python addition | 17 × 23 | French greeting with open `<think>` |
| --- | ---: | ---: | ---: |
| Stock | 16/16 | 9/9 | 32/32 |
| Track1 | 11/11 | 1/1 | 32/32 |

Coding and math used an empty `<think></think>` block. Both models gave the correct sum function and product (391). Inferrax emitted `<|im_end|>` (124900) on all four completions. Temper excluded the stop from its ID arrays and reported `stop` with one extra completion token. Both reasoning traces reached the 32-token cap.

We repeated the two chat prompts with a 128-token cap using `inferrax decode MODEL IDS 128 --kv-cache fp16` on `db94d32`, first with DemandKV off and then with `--demandkv --demandkv-budget 8192`. Both runs matched Temper through `</think>Bonjour` (38/38 IDs on stock, 54/54 on Track1). Inferrax then emitted 124900 at positions 39 and 55 respectively, matching Temper's reported stop lengths.

### Warm LFM3 measurements

Each row is a single measurement. The short case is the 19-token reasoning prompt with 32 output IDs. For retrieval, we inserted an eight-digit code halfway through 4,096 tokens of numbered records. **All eight long runs returned exactly `[26432, 4286, 1616, 124900]`** (`73918426` and the stop). An 8,192-token budget covers the entire request. A 1,024-token budget exercises sparse decode. Only three decode intervals follow the first ID on this prompt.

| LFM3 | Input | Build / budget | Prefill tok/s | Decode tok/s | TTFT ms | RSS GiB | Metal GiB | Footprint GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 19 | `d181f09` | 1025.22 | 87.66 | 18.53 | 3.506 | 3.398 | 3.658 |
| Stock | 19 | off | 1004.58 | 85.43 | 18.91 | 3.285 | 3.398 | 3.648 |
| Stock | 19 | 8192 | 978.36 | 79.60 | 19.42 | 3.552 | 3.409 | 3.672 |
| Stock | 19 | 1024 | 1015.92 | 81.41 | 18.70 | 3.546 | 3.409 | 3.671 |
| Stock | 4096 | `d181f09` | 2868.53 | 78.65 | 1427.91 | 3.506 | 3.492 | 3.760 |
| Stock | 4096 | off | 2790.52 | 77.63 | 1467.83 | 3.292 | 3.492 | 3.751 |
| Stock | 4096 | 8192 | 2689.88 | 20.84 | 1522.74 | 3.552 | 3.425 | 3.807 |
| Stock | 4096 | 1024 | 2582.00 | 34.29 | 1586.37 | 3.559 | 3.425 | 3.733 |
| Track1 | 19 | `d181f09` | 1044.08 | 88.32 | 18.20 | 3.374 | 3.398 | 3.648 |
| Track1 | 19 | off | 1035.15 | 84.59 | 18.35 | 3.527 | 3.398 | 3.646 |
| Track1 | 19 | 8192 | 1017.77 | 81.77 | 18.67 | 3.552 | 3.409 | 3.669 |
| Track1 | 19 | 1024 | 973.40 | 78.31 | 19.52 | 3.217 | 3.409 | 3.672 |
| Track1 | 4096 | `d181f09` | 2865.56 | 77.09 | 1429.39 | 3.374 | 3.492 | 3.750 |
| Track1 | 4096 | off | 2854.13 | 76.79 | 1435.12 | 3.527 | 3.492 | 3.750 |
| Track1 | 4096 | 8192 | 2701.03 | 20.63 | 1516.46 | 3.585 | 3.425 | 3.799 |
| Track1 | 4096 | 1024 | 2572.74 | 32.59 | 1592.08 | 3.297 | 3.425 | 3.746 |

DemandKV reduced sampled Metal allocations in the long case but slowed decode. It keeps the full history in RAM here. On that build, the larger budget still ran attention on the CPU during decode. One retrieval probe per checkpoint cannot establish general recall.

### Qwen4-35B-A3B-MLX-4bit

**All runs matched the baseline on 13/13 IDs.** The 39-token math prompt produced `391` and the 4,096-token probe produced `73918426`, both followed by stop ID 248046. The off rows show per-column medians of three fresh processes per build. The on rows come from one process. The short answer gives three decode intervals and the long answer gives eight.

| Qwen4 | Input | DemandKV budget | Prefill tok/s | Decode tok/s | TTFT ms | RSS GiB | Metal GiB | Footprint GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d606eae` | 39 | off | 20.27 | 15.50 | 1923.78 | 5.437 | 5.724 | 6.019 |
| `db94d32` | 39 | off | 19.04 | 15.77 | 2047.80 | 5.314 | 5.724 | 6.015 |
| `db94d32` | 39 | 1024 | 22.65 | 19.51 | 1722.13 | 6.031 | 5.492 | 5.805 |
| `d606eae` | 4096 | off | 774.80 | 9.90 | 5286.50 | 5.437 | 6.609 | 6.943 |
| `db94d32` | 4096 | off | 710.30 | 10.44 | 5766.54 | 5.314 | 6.609 | 6.938 |
| `db94d32` | 4096 | 1024 | 12.56 | 9.08 | 326229.51 | 6.031 | 5.497 | 6.415 |

**Zero performance regression is unconfirmed.** With DemandKV off, median long prefill fell 8.3% and median decode rose 5.5%. The prefill ranges overlap (709.26–774.99 tok/s on the baseline and 686.11–758.55 on the branch). The sampled Metal allocations were unchanged. These runs used a 4 GiB expert cap and include expert reads.

**On `db94d32`, the first token took 326.23 seconds** with DemandKV on for the long prompt. Paged global attention bypassed the resident layer-major prefill path. The fallback processed small spans and computed global attention on the CPU. Sampled Metal allocation fell by 1.11 GiB compared with off, while peak RSS increased. We briefly sampled the process stack during this run. The single observation includes any sampling overhead.

### Qwen4 with one-layer Metal staging

On the same M4 Max (14 CPU cores, 32 GPU cores, 36 GiB, macOS 27.2.1, Rust 1.100.1), we reran the release trace at `52f79d1` with `Qwen4-35B-A3B-MLX-4bit`. We used `--shared-cache-mib 2048 --expert-cache-mib 4096 --kv-cache fp16`, first with DemandKV off, then with `--demandkv --demandkv-budget 1024`. Each configuration ran in a fresh process with the warmup and timing conventions above. These are single observations.

| DemandKV | Input | Output IDs | Prefill tok/s | Decode tok/s | TTFT ms | RSS GiB | Metal GiB | Footprint GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 39 | 4 | 18.72 | 17.76 | 2083.18 | 5.104 | 5.724 | 6.025 |
| 1024 | 39 | 4 | 19.18 | 13.51 | 2033.61 | 5.573 | 5.699 | 6.105 |
| Off | 4096 | 9 | 692.44 | 10.42 | 5915.33 | 5.104 | 6.609 | 6.948 |
| 1024 | 4096 | 9 | 701.94 | 6.95 | 5835.25 | 5.573 | 6.408 | 6.924 |

**4K TTFT dropped from 326,229.51 ms on `db94d32` to 5,835.25 ms with DemandKV on** (55.9× faster to first token). Both modes emitted identical IDs for math `[18,24,16,248046]` and retrieval `[22,18,24,16,23,19,17,21,248046]`, giving **13/13** including stops. Relative to off in this run, sampled Metal fell by 0.201 GiB and peak RSS rose by 0.469 GiB. Decode was 33% slower over eight intervals. The small TTFT difference between on and off needs more runs to establish a speed advantage.

A separate instrumented run with `EMLX_PREFILL_PROF=1` confirmed layer-major prefill. Logging `Stage::prepare` showed one 8,388,608-byte allocation and the same Metal buffer for all ten global layers at 4K. The staging buffer grows with sequence length. The 1,024-token budget controls sparse decode, and the full KV history remains in RAM. The sampled Metal column can miss transient allocations.

### Wave 2 LFM3 and three-pass LoopRes

The BF16 `LFM3-1.7B-ReDAPT-3Pass` checkpoint stores `model.loopres.weight` in an indexed shard. At `52f79d1` it failed to load because the decoder expected `loopres.weight`. We measured both models after the fix in `3495835`, using the same M4 Max and release trace with `--shared-cache-mib 4096 --expert-cache-mib 0 --kv-cache fp16` and DemandKV off. Each model ran once in a fresh process. The one-pass control was BF16 `LFM3-1.7B-Wave2-Best`.

| Passes | Case | Input | Output IDs | Prefill tok/s | Decode tok/s | TTFT ms | RSS GiB | Metal GiB | Footprint GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Code | 28 | 12 | 1471.93 | 88.41 | 19.02 | 3.358 | 3.390 | 3.646 |
| 3 | Code | 28 | 12 | 663.00 | 36.15 | 42.23 | 3.333 | 3.411 | 3.674 |
| 1 | Math | 26 | 2 | 1403.92 | 87.99 | 18.52 | 3.358 | 3.394 | 3.646 |
| 3 | Math | 26 | 2 | 628.24 | 36.26 | 41.39 | 3.336 | 3.416 | 3.674 |
| 1 | Chat | 19 | 32 | 1049.40 | 88.52 | 18.11 | 3.358 | 3.398 | 3.648 |
| 3 | Chat | 19 | 31 | 471.30 | 36.14 | 40.31 | 3.342 | 3.422 | 3.677 |
| 1 | Retrieval | 4096 | 4 | 2846.98 | 77.99 | 1438.72 | 3.358 | 3.492 | 3.752 |
| 3 | Retrieval | 4096 | 4 | 1332.79 | 27.86 | 3073.26 | 3.348 | 3.609 | 3.872 |

We passed each short prompt's comma-separated IDs to Temper 0.1.0 via `temper infer MODEL --raw --token-ids IDS --temperature 0 --max-tokens 32 --json`. **ReDAPT matched 42/42 returned IDs** (11 code, 1 math, 30 chat), including the closing thought and `Bonjour`. Wave2-Best matched 44/44 (11, 1, 32), reaching the chat cap during reasoning. For every stopped response, Inferrax also emitted 124900 and matched Temper's completion count. Temper omits that stop from its array. Math gives only one decode interval.

Both models retrieved `[26432,4286,1616,124900]` at 4K. Separate checks with `--demandkv --demandkv-budget 1024` preserved all four outputs on each model. The two checkpoints have different weights, so the timings compare the deployed models and do not isolate the cost of recurrence.

### Wave2-Best attention and static budgets

We instrumented a separate release trace to compare the raw FP32 vocabulary logits from prefill and each decode step. With `--attn-temp-auto`, **all 6,400,000 values matched bit for bit** across code, math, chat and 4K retrieval (50 output decisions × 128,000 logits). With `--attn-temp-gain 1.25`, the first logit vector changed for every prompt. Chat first diverged at output ID 15. Code, math and retrieval kept their greedy IDs.

For a separate boundary check we repeated the 4K input four times and stepped with a fixed token. All six global layers recorded gain 1 at zero-based position 16,384 and 1.0000063 at 16,385 with auto enabled. The greedy IDs at positions 16,383–16,387 matched across two runs per mode. Raw logits varied even between two default runs (maximum absolute difference 0.06195 at 16,383), so we cannot claim bit-exact 16K output.

With `--demandkv --demandkv-budget 1024` and no router, we logged the initial allocation at first decoder construction, before warmup. The decoder selected full-attention layers from the checkpoint configuration. We independently read the BF16 projections, computed the FP64 scores and sorted the marginal gains for 16-token increments. All six allocations agreed.

| Global layer (zero-based) | Score | Initial tokens per KV head |
| ---: | ---: | ---: |
| 2 | 2485.5933 | 1056 |
| 6 | 2364.0415 | 1040 |
| 10 | 2333.2314 | 1024 |
| 14 | 2488.1212 | 1056 |
| 18 | 2033.8551 | 960 |
| 22 | 2215.8967 | 1008 |

The score sums `sqrt(energy × participation ratio)` over Q, K, V and output projections. For Gram matrix G, energy is tr(G) and participation ratio is tr(G)² / tr(G²). Higher scores received at least as many tokens, with a tie at the 16-token resolution. The total was 6,144 per KV head. Later decoders reused the static plan. Runtime miss feedback can move pages during decode.

### Reproduce the M4 Max decoder comparison

Set `MODEL` to an immutable local checkpoint directory. Use 4,096 MiB shared cache and zero expert cache for LFM3, or 2,048 and 4,096 MiB respectively for Qwen4. The trace uses the `serve` flag parser and calls the decoder directly. Short rows include the prompt IDs for reference runs.

```bash
set -e
cargo build --release --example demandkv_trace
trace=target/release/examples/demandkv_trace
set -- --model "$MODEL" --shared-cache-mib 4096 --expert-cache-mib 0 --kv-cache fp16
"$trace" "$@"
"$trace" "$@" --demandkv --demandkv-budget 1024
# For Wave2-Best, also compare greedy IDs under both temperature flags.
"$trace" "$@" --attn-temp-auto
"$trace" "$@" --attn-temp-gain 1.25
# Also run the full-budget control for LFM3.
"$trace" "$@" --demandkv --demandkv-budget 8192

# Use d606eae for Qwen4 and d181f09 for LFM3.
control=$(mktemp -d)
git archive d181f09 | tar -xf - -C "$control"
cp examples/demandkv_trace.rs "$control/examples/"
(cd "$control" && cargo rustc --release --example demandkv_trace -- --cfg baseline)
"$control/$trace" "$@"
```

---

## ReFrame on M4 Max

Apple M4 Max, 36 GiB unified memory, macOS 27.2.1, Rust 1.100.1, release builds. The [scheduler trace](examples/reframe_trace.rs) submits four different service logs at once to `Qwen4-35B-A3B-MLX-4bit`. Each has 6,080 input tokens and generates 64 greedy IDs. A 512-token prefill and four-token generation warm the model first. All runs use FP16 KV, a 6,144-token context, a 24,576-token scheduling budget, 2 GiB of shared weight cache, a 4 GiB expert cap, no drafting and no prefix reuse.

Static scheduling assigns one full-context page per slot. We configured one slot to model a fixed KV budget, forcing three requests to queue even with physical memory available. ReFrame has two slots and one 128 MiB shared KV slab. Each request reserves 6,143 positions across ten layers at 2,048 bytes per position per layer (119.98 MiB). A second request needs a loan. The two-slab control keeps the same concurrency with an extra 128 MiB of shared KV.

| Run | Slots | Trace (s) | p95 TTFT (s) | TPOT (ms) | RSS (GiB) | Footprint (GiB) | Metal (GiB) | Borrow / return / planes restored | IDs matching first static run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static `f194c10` | 1 | 51.929 | 48.279 | 62.853 | 5.947 | 7.267 | 6.919 | 0/0/0 | 256/256 |
| Static replay | 1 | 54.770 | 51.280 | 70.275 | 5.050 | 7.216 | 6.879 | 0/0/0 | 77/256 |
| Branch default (off) | 1 | 53.621 | 49.577 | 65.549 | 5.940 | 7.259 | 6.919 | 0/0/0 | 110/256 |
| ReFrame, one shared slab | 2 | 46.827 | 41.510 | 98.157 | 5.608 | 7.178 | 6.823 | 2/2/296 | 20/256 |
| ReFrame, two shared slabs | 2 | 44.807 | 39.947 | 85.464 | 5.931 | 7.292 | 6.954 | 0/0/0 | 20/256 |

Each row is one fresh process. Times run from submission through the last scheduler tick, including synchronous restores and excluding tokenization, loading and warmup. With four requests the nearest-rank p95 is the slowest first token. TPOT is the sum of last-minus-first token times divided by 252 intervals. RSS and Mach physical footprint are process lifetime peaks. Metal is the maximum `currentAllocatedSize` sampled after warmup and each tick, so it can miss transient allocations. The three memory measures overlap. The host already had swap in use.

Against the first static run, ReFrame finished 9.8% sooner and reduced p95 TTFT by 14.0%, while TPOT increased 56.2%. The first request waited longer (14.162 vs 7.711 s) because a tick returns both prefills together.

Before admission the warm ReFrame expert cache held 3.958 GiB. One cold slab changed ownership in each wave, with at most one outstanding loan. The final expert budget was 4 GiB with zero active loans, live blocks or waiters. The 296 restores count individual projection planes reloaded on return. Compared with the two-slab control, lending saved one shared slab and cost 2.020 s. Expert reads during the timed trace totaled 75.96 GiB vs 71.59 GiB static.

**Exact parity against the old static binary failed.** We compared raw token IDs by request and position. The original binary also changed its own answers on replay (77/256 matches). ReFrame orders sparse attention blocks and groups experts by ID to reduce sensitivity to GPU scheduling and cache residency. A separate replay of the one-slab ReFrame configuration reproduced all 256 IDs. Its timing is excluded because the test suite ran concurrently.

With the same two-slot scheduler, lending and the two-slab control matched 218/256 IDs. Two sequences matched completely. The other two first differed at generated tokens 30 and 42 (one-based). The cause of the remaining divergence is unresolved.

The default path used no loans and its trace, p95 and TPOT fell within the two static measurements. These samples cannot establish zero regression.

Before the scheduling fix, two long prompts shared a tick and bypassed layer-major prefill. The engine revisited the experts in eight-token spans. We stopped both the two-slot `f194c10` control and the original two-slot `3b0b751` ReFrame run after 65 seconds without a first token. ReFrame now prefills those prompts separately within the tick and batches decode. The comparison with one static slot includes both the scheduling change and greater concurrency.

A separate release-server check submitted two concurrent 5,603-token prompts to `/v1/completions`. Both completed with eight output tokens. Afterward `/health` showed one loan, one return, 81 restored planes and no reserved KV bytes. Inkling-2-Mini and Muse-Glimmer rejected `--reframe` with a Qwen4-only startup error.

### Reproduce the trace

Set `MODEL` to an immutable local copy of the checkpoint. The baseline uses the same example compiled against the older API. It has no ReFrame flag.

```bash
set -e
base=$(mktemp -d)
git worktree add --detach "$base" f194c10
(cd "$base" && cargo build --release)
cp examples/reframe_trace.rs "$base/examples/"
(cd "$base" && cargo rustc --release --example reframe_trace -- --cfg baseline)
cargo build --release --example reframe_trace
args=(--model "$MODEL" --expert-cap 4g --shared-cache-mib 2048 --kv-cache fp16 --no-draft --prefix-cache-entries 0)
trace=target/release/examples/reframe_trace
"$base/$trace" "${args[@]}" --cc 1
"$base/$trace" "${args[@]}" --cc 1
rm "$base/examples/reframe_trace.rs"
git worktree remove "$base"
"$trace" "${args[@]}" --cc 1
"$trace" "${args[@]}" --cc 2 --reframe
"$trace" "${args[@]}" --cc 2 --reframe --reframe-kv-frames 2
```

---

## Short-Prompt Decode Benchmarks (128 Output Tokens)

### Model 1: Qwen4-35B-A3B (4-bit MoE, 35B total / 3B active)

- **Checkpoint**: `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` (affine 4-bit group-64, BF16 scales/biases, 40 layers, hybrid GatedDeltaNet + GQA + hyperconnections + PLE)
- **Draft model (speculative rows)**: `RadixArk/Qwen4-35B-A3B-Dflash2`, quantized on-load to **MXFP4** (`135.9 MiB` weights), adaptive Dinkelbach depth sizing, bit-exact greedy parity verified against ordinary `inferrax`
- **Workload**: Short-prompt decode (41-token coding prompt and 54-token chat prompt, 128 output tokens each, warm weights with fresh KV/recurrent state per trial)

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Cold Boot | Peak Phys Footprint | vs Apple MLX (Coding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mlx-rs`** (`OminiX-MLX`, SSD PLE, greedy) | 77.1 tok/s | 259.9 ms | 76.7 tok/s | 225.1 ms | 2.3-3.1 s | 19.80 GiB | 0.95× |
| **Apple MLX** (`mlx 0.32.5`, greedy, full model) | 81.5 tok/s *(79.6-83.4)* | 55.4 ms | 84.9 tok/s *(83.3-86.5)* | 65.4 ms | ~4.5 s | 19.72 GiB | 1.00× |
| **inferrax** (ordinary greedy, bounded MoE cache) | **182.8 tok/s** *(178.3-182.8)* | 71.0-73.0 ms | **181.1 tok/s** *(177.9-181.1)* | 88.2-89.3 ms | **0.22 s** | **11.03-12.51 GiB** | **2.24× faster**, **37-44% less RAM** |
| **LM Studio** (`Splash 1.8.0` + DFlash2) | 258.4 tok/s *(242-286)* | - | - | - | 16.7-24.6 s | 22.52 GiB | 3.17× |
| **inferrax `v0.1.0` + DFlash2** (`mxfp4`, linear) | **274.9 tok/s** *(68.9% acc)* | 74.3 ms | **227.5 tok/s** *(63.5% acc)* | 92.7 ms | **0.22 s** | **12.51 GiB** | **3.37× faster**, **37% less RAM** |
| **inferrax `v0.1.1` + DFlash2** (`mxfp4`, tree, FP16 KV) | **264.0-288.0 tok/s** *(71.3% acc)* | 84.0 ms | 112.6-138.0 tok/s* | 109.0 ms | **0.22 s** | **12.98 GiB** | **up to 3.53× MLX / 3.74× mlx-rs** |
| **inferrax `v0.1.1` (`--kv-cache int8`, ordinary)** | **163.7 tok/s** | **68.7 ms** | **161.7 tok/s** | 105.7 ms | **0.22 s** | **19.0 GiB** | **2.01× MLX**, `0.020` KLD |
| **inferrax `v0.1.1` + DFlash2 (`--kv-cache int8`)** | **320.6 tok/s** | 92.0 ms | **176.7 tok/s** | 114.9 ms | **0.22 s** | **19.0 GiB** | **3.93× MLX / 1.24× LM Studio** |

*\*Note: `v0.1.1` FP16 short-prompt runs and `mlx-rs` runs were captured while desktop video encoding used ~30% background GPU; `v0.1.1` coding still reached `288.0 tok/s` peak (`264.0` median) at `12.98 GiB` peak footprint and `0 B` swap. `--kv-cache int8` runs use warm 19 GiB expert cache (`0 B` swap).*

### Model 2: Inkling-2-Mini (Looped 48-Visit MoE, Mixed NVFP4 + MXFP8 + DFlash2 Tree & Native DSpark)

- **Checkpoint**: `lmstudio-community/Inkling-2-Mini-MLX-4bit` (`17.27 GiB` on disk, 24 physical layers unrolled into 48 visits via 3-pass looped core `6..17`, mixed NVFP4 `weight_scale_2` layers `0..19` + MXFP8 layers `20..23`, sliding-window + global banded-relative-bias attention with sinks & sigmoid gates, static/dynamic k=4 short convs, Block AttentionResidual, loop MessageControllers)
- **Branching-tree DFlash2 & native 8-token DSpark (`src/dflash2.rs`, `src/dspark.rs`)**:
  - **DFlash2** (`incoai/Inkling-2-Mini-DFlash2`, `--draft-format mxfp8`, `9.8–9.9 s` load): 15-node branching speculative tree verified in a single Metal 4.1 command buffer with deferred GPU conv/KV compaction (`ops_conv_hist_restore_batch` + `ops_tree_accept_kv_batch`) and **100% bit-exact greedy parity** across all 6 short & long prompts (`0.000e0` across 40/40 attention tree/serial cases)
  - **DSpark / MTP** (`mtp.safetensors`, `606 MiB`, `0.43 s` cold boot): standalone zero-sync GPU Markov RNN drafter with **100% bit-exact greedy parity** on both Metal 4.1 and Metal 3.2
- **Modular Metal 4.1 ops (`src/ops.rs`, `native/ops.{metal,inc}`)**: native Metal 4.1 `MTL4` concurrent auto-hazard tape, 8 KB SRAM hybrid `16×32` Affine4 NAX multi-projection, 4-tier 16-lane coalesced register-resident small-batch MoE (`s2/s4/s8/s16`, NVFP4 & MXFP8), Metal 4.1 NAX16 FP32 Affine4 MoE, direct-device `ops_attn_split_nax` (FP16 & INT8 KV) + `ops_attn_flash_nax_hd128_{fp16,int8}` prefill, and zero-SRAM-bloat `ops_attn_residual_fast`
- **Cross-engine fidelity vs Apple MLX (`mlx_vlm 0.8.3`, 64 full-vocab 200,058-token steps)**: FP16 KV Mean KLD = **`0.00235`** (**`100.0%` Top-1**, `100.0%` Top-5, PPL `9.836` vs `9.850`); INT8 KV Mean KLD = **`0.00548`** (**`100.0%` Top-1**, `100.0%` Top-5, PPL `9.944`)

| Engine & Mode | Short Code (128 / 512 tok) | Short Think / Chat (128 tok) | 4K Decode (TTFT) | 16K Decode (TTFT) | Peak Phys (Short / 4K / 16K) | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple MLX** (`mlx_vlm 0.8.3`, full load) | 43.5 tok/s / — | — / 43.3 tok/s | 40.6 tok/s (3.39 s) | 39.1 tok/s (11.51 s) | 17.0 / 23.0 / **46.0 GiB** | 0.0 MiB |
| **LM Studio** (`oMLX 0.12.0`, `15.41 s` load) | 57.8 tok/s / — | 57.8 / 48.0 tok/s | 46.2 tok/s (9.11 s) | 52.1 tok/s (21.16 s) | 17.0 / 18.0 / 19.0 GiB | 0.0 MiB |
| **inferrax `v0.1.1`** (ordinary, FP16 KV, 16 GiB cap) | 75.2 / 73.6 tok/s | 74.2 / 74.3 tok/s | 73.2 tok/s (**1.23 s**) | 67.8 tok/s (**5.12 s**) | **16.0 / 17.0 / 17.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1` + DSpark** (`FP16 KV`, `0.43 s` load) | **144.7 / 148.1 tok/s** *(3.3× MLX)* | 124.0 / 85.9 tok/s | 124.2 tok/s (**1.30 s**) | 118.4 tok/s (**5.55 s**) | **16.0 / 17.0 / 18.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1` + DFlash2** (`INT8 KV`, `9.75 s` load) | **186.8 / 116.0 tok/s** *(4.3× MLX)* | **157.1 / 91.3 tok/s** | **136.8 tok/s** (**2.01 s**) | **112.7 tok/s** (**7.50 s**) | **17.0 / 18.0 / 18.0 GiB** *(2.56× less RAM)* | **0.0 MiB** |
| **inferrax `v0.1.1` + DFlash2** (`FP16 KV`, `9.88 s` load) | **207.0 / 153.1 tok/s** *(4.76× MLX / 3.58× LMS)* | **171.9 / 110.3 tok/s** | **168.4 tok/s** (**1.26 s**, *7.2× LMS*) | **150.0 tok/s** (**5.27 s**, *4.0× LMS*) | **17.0 / 18.0 / 19.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1`** (ordinary, INT8 KV, **8 GiB cap**) | 24.4 tok/s / — | — / 25.5 tok/s | 24.6 tok/s (11.4 s) | — | **9.4 / 10.0 GiB** *(fits 16 GB Mac)* | **0.0 MiB** |

*(100% needle recall `COBALT-8821-DELTA` and **30/30 100% bit-exact greedy parity** across ordinary, DSpark, and DFlash2 on both FP16 and INT8 KV across all 6 workloads. Measured on Apple M5 Max 64 GB.)*

### Model 3: Mistral 5 95B-A7B (MoE + MTP, 95B total / 7B active)

- **Checkpoint**: Mistral Large 5 architecture (`mistral_large5`, 40 layers, 512 routed experts/layer, 10 active/token, hybrid multi-step GDP + sparse-indexer MQA + 3-stream wide residual + native MTP head), **46.55 GiB on disk** (`1,753` tensors)
- **Workload**: Short-prompt Python Dijkstra coding prompt (`max_tokens=128`, greedy decoding, OpenAI SSE streaming via `inferrax serve` vs direct `omlx` / `mlx 0.32.5` generation)

| Engine & Memory Profile | Warm Decode | Warm TTFT | Cold TTFT / Load | MTP Acc | Peak Phys Footprint | macOS Swap Delta | Fits 32-36 GiB Mac? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`mlx-rs`** (`OminiX-MLX`) | *(unsupported)* | - | - | - | - | - | No (`mistral_large5` N/A) |
| **LM Studio** (`oMLX 0.12.0`) | *(refused @ 55%)* | - | - | - | *(48.88 GB > 37.02 GB cap)* | - | **No** |
| **Apple MLX** (`mlx 0.32.5` + `omlx 0.8.8`, full model) | 58.8 tok/s *(57.4-60.1)* | 72.5-82.0 ms | 33.3 s / 10.95 s | - | **42.62 GiB** | **+5.20 GiB** | **No** *(exceeds GPU budget)* |
| **inferrax** `MXFP4` + MTP (`12 GiB` expert cap) | 25.5 tok/s | 572 ms | 0.98 s / 3.0 s | 61.4% | **16.08 GiB** | **0.00 GiB** | Yes *(even 24 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`16 GiB` expert cap) | 52.8 tok/s | 253 ms | 1.60 s / 3.0 s | 61.2% | **20.32 GiB** | **0.00 GiB** | Yes *(24-32 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`19 GiB` cap, ~23 GiB profile) | **91.1 tok/s** *(89.6-91.1)* | 166 ms | 1.62 s / 3.0 s | 66.4% | **23.19 GiB** | **0.00 GiB** | **Yes (32-36 GiB Macs)** |
| **inferrax** `MXFP4` + MTP (`28 GiB` cap, warm working set) | **160.1 tok/s** *(158.0-160.1)* | 105 ms | 1.57 s / 3.0 s | 61.3% | **24.95 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB Mac)** |
| **inferrax** `NVFP4` + MTP (`28 GiB` cap, warm working set) | **145.8 tok/s** *(145.0-145.8)* | 112 ms | 1.74 s / 3.4 s | 56.0% | **24.96 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB Mac)** |

### On-load Quantization Scaling (Mistral 5 95B-A7B, warm target bench)

<p align="center">
  <img src="assets/quant_scaling.svg" alt="On-load Metal 4.1 Weight Quantization Scaling" width="100%"/>
</p>

| Shared Weight Format (`--quant`) | Shared Weight RAM | Ordinary Decode (`lookahead=0`) | MTP Decode (`lookahead=3`) |
| --- | ---: | ---: | ---: |
| `bf16` | ~9.0 GiB | 42.7 tok/s | 103.7 tok/s |
| `native` *(default)* | 4.31 GiB | 72.6 tok/s | 140.8 tok/s |
| `nvfp4` *(native `lm_head`)* | 2.76 GiB | 106.4 tok/s | 171.1 tok/s |
| `mxfp4` *(native `lm_head`)* | 2.67 GiB | 111.3 tok/s | 160.1-171.0 tok/s |
| `int4-row` *(native `lm_head`)* | 2.57 GiB | **117.5 tok/s** | **175.0 tok/s** |

*(DRAM-ring microbenchmark `examples/quant_ratio`: 4-bit formats reach **3.3×-4.5×** speedup over FP16 at `M=1` at `430-473 GB/s` effective bandwidth, and **1.4×-1.6×** over FP16 at `M=512` via Metal 4.1 NAX `128×64` kernels at `76-92 TFLOPS`.)*

---

## Long-Context Prefill (`pp`) & Decode (`tg`) Benchmarks (4K to 120K Tokens)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/long-context-dark.png">
    <img src="docs/long-context-light.png" alt="Long-context 4K to 120K prefill, decode, and peak memory comparison across inferrax v0.1.1, inferrax v0.1.0, LM Studio (Splash 1.8.0 / oMLX 0.12.0), Apple MLX, and mlx-rs on Qwen4-35B-A3B and Mistral 5 95B-A7B." width="900">
  </picture>
</p>

All long-context runs disable prefix caching (`--prefix-cache-entries 0` on `inferrax`, unique per-length prompt salts on LM Studio with `cached_tokens=0` verified, `temperature=0.0`, 64 generated tokens) so every point measures a full fresh prefill and decode pass.

### Qwen4-35B-A3B (Sparse QSA) vs `v0.1.0`, LM Studio Splash, Apple MLX & `mlx-rs` (`4K` to `120K`)

- **`inferrax v0.1.1`** (Metal 4.1 WY-NAX DeltaNet + Sparse QSA + Metal 4 residency fix + DFlash2 tree): loads in `0.22 s`, warm `--expert-cache-mib 20480`, `0 B` swap across all points (`4K` to `120K`), 100% needle recall (`COBALT-8821-DELTA`).
- **LM Studio** (`splash 1.8.0`, default load `-c 131072`): loads in `16.7-24.6 s` at `22.52-23.49 GiB` Mach `phys_footprint` with built-in DFlash2 speculation enabled.
- **Apple MLX** (`mlx-vlm 0.8.3` / `mlx 0.32.5`): external PLE loader (`cache_rows=0`), `mx.set_cache_limit(256 << 20)`, 2048-token prefill chunks.
- **`mlx-rs`** (`OminiX-MLX/qwen4-mlx`, SSD PLE offload): loads in `2.29-2.51 s`; single-pass prefill spikes to `43.86 GiB` (`+6.58 GiB` swap) at `15,168` tokens (stopped before 32K to avoid OOM).

| Prompt Tokens | `mlx-rs` `pp` / `tg` (`phys`) | Apple MLX `pp` / `tg` | `inferrax v0.1.0` + DF2 `pp` / `tg` | **`inferrax v0.1.1` + DF2 `pp` (TTFT) / `tg` (`peak`)** | LM Studio Splash `pp` (TTFT) / `tg` (`phys`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,713 | 1,128 / 51.4 (23.94G) | 1,364 / 56.8 | 3,428 / 112.8 | **4,918** (0.76 s) / **215.8** *(3.8× MLX)* (20.33G) | 4,979 (0.75 s) / 262.0 (22.52G) |
| 15,167 | 698 / 15.0 (43.86G, +6.6G sw) | 1,935 / 44.6 | 3,389 / 138.3 | **4,777** (3.18 s) / **161.5** *(1.10× LMS pp)* (21.30G) | 4,350 (3.49 s) / 178.8 |
| 30,496 | *(stopped: swap)* | 1,985 / 53.9 | 3,275 / 110.3 | **4,646** (6.56 s) / **214.7** *(1.10× LMS pp, 4.0× MLX)* (21.66G) | 4,231 (7.21 s) / 223.5 |
| 61,346 | *(stopped: swap)* | 1,550 / 20.1 | 3,154 / 146.6 | **4,430** (13.85 s) / **175.6** *(1.23× LMS pp, 8.7× MLX)* (23.17G) | 3,588 (17.11 s) / 212.3 (23.49G) |
| 113,244 | *(stopped: swap)* | *(not run)* | 2,766 / 97.9 *(ord)* | **4,139** (27.36 s) / **196.3** *(1.21× LMS pp, 2.0× v0.1.0)* (25.68G) | 3,422 (33.10 s) / 237.6 |

**Qwen4-35B-A3B with `--kv-cache int8`** (1.97× smaller packed INT8 KV cache, full NAX QSA prefill + INT8 NAX Split-K decode, Mean KLD = `0.02023`, `95.3%` Top-1, `100.0%` Top-5, **100% needle recall 4K–113K**, `0 B` swap):

| Prompt Tokens | Ordinary `--kv-cache int8` `pp` (TTFT) / `tg` (`peak`) | DFlash2 + `--kv-cache int8` `pp` (TTFT) / `tg` (`peak`) | Needle |
| ---: | ---: | ---: | :---: |
| 3,713 | 3,157 (1.18 s) / 138.7 *(20.0 GiB)* | **3,845** (0.97 s) / **200.6** *(20.0 GiB)* | Pass |
| 15,167 | 3,766 (4.03 s) / 150.3 *(21.0 GiB)* | **4,332** (3.50 s) / **185.9** *(21.0 GiB)* | Pass |
| 30,496 | 3,813 (8.00 s) / 153.1 *(22.0 GiB)* | **4,207** (7.25 s) / **231.5** *(22.0 GiB)* | Pass |
| 61,346 | **5,771** (**10.63 s**) / 145.8 *(23.0 GiB)* | 3,850 (15.93 s) / **192.8** *(22.0 GiB)* | Pass |
| 113,244 | **5,014** (**22.58 s**) / 130.8 *(25.0 GiB)* | 3,539 (32.00 s) / **212.6** *(24.0 GiB)* | Pass |

### Qwen4-35B-A3B Tight Bounded Expert Caps (`4 GB` & `8 GB`, Single Stream, Ordinary Greedy)

Measured across 2 rounds of 8 short 200-token prompts + a 9,813-token long prompt (`--kv-cache int8 --prefix-cache-entries 0`, `0.0 MiB` swap, no draft head). `v0.1.1` combines active-layer `ExpertCache` pinning, decode hit/miss GPU-I/O overlap, a single-pass `16384` outer prefill slab for tight caps, and 64-expert pipelined prefill micro-groups:

| Expert Cap | Short Decode Median (2 Rounds) | Short Peak Prompt | 9.8K Prompt TTFT (`pp`) | Peak Phys Footprint | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4 GB** (`--expert-cache-mib 4096`) | **31.0–32.1 tok/s** | 34.5 tok/s | **2.50 s** (`3,928 tok/s`) | **8.00–8.56 GiB** | **0.0 MiB** |
| **8 GB** (`--expert-cache-mib 8192`) | **46.8–49.1 tok/s** | 53.8 tok/s | **2.47–2.92 s** (`3,981 tok/s`) | **12.00–13.00 GiB** | **0.0 MiB** |

*(Checkpoints that include native 4-stream HC `mtp.*` weights automatically enable `inferrax`'s built-in Qwen4 MTP drafter; `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` ships without `mtp.*` tensors.)*

### Concurrent 4×16K Shared-Prefix Serving (`--cc 4 --prefix-cache-entries 4`, Issue #15)

In `v0.1.0`, simultaneous requests sharing a long prefix serialized and re-prefilled the entire prefix (and popping the sole cache entry for request 1 forced peers 2-4 to miss). `v0.1.1` adds single-CB GPU blit state cloning (`emlx_clone_buffers_raw`) for warm concurrent sharing and leader/peer coalescing for cold bursts:

| Version & Wave (4 simultaneous ~15.2K shared-prefix requests, 64 out each) | Mean TTFT | Max TTFT | Total Wall | Aggregate Decode | Warm Prefix Hits | Peak Phys | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inferrax v0.1.0` (Issue #15 baseline, ~20.9K shared prefix) | 78,780 ms | - | - | 7.0 tok/s | 1 / 4 | 29.01 GiB | - |
| **`inferrax v0.1.1` Cold Wave** (cold prefix coalescing + GPU blit-clones) | **7,882 ms** *(10× faster)* | 9,107 ms | 11.28 s | **22.7 tok/s** | coalesced | 23.45 GiB | **0.0 MiB** |
| **`inferrax v0.1.1` Warm Wave** (all 4 simultaneous peers clone warm GPU prefix) | **307 ms** *(256× faster)* | **371 ms** | **2.26 s** | **110.6 tok/s** *(15.8×)* | **4 / 4** (`15,139` tok) | 25.36 GiB | **0.0 MiB** |

### Mistral 5 95B-A7B (`4K` to `120K`, DSA Sparse Attention + MTP, 19 GiB Cap)

Measured with `--quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --lookahead 4` (`3.58 s` cold boot, `0 B` macOS swap added across every length). On the exact same 64 GiB M5 Max, **LM Studio (`omlx 0.12.0`) refused to load this checkpoint at 55%** (`48.88 GB` exceeds the `37.02 GB` dynamic memory ceiling) and **`mlx-rs` (`OminiX-MLX`) does not implement `mistral_large5`**.

| Prompt Tokens | Prefill `pp` | TTFT | Decode `tg` | MTP Acc | Peak Phys Footprint | macOS Swap Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,464 | **1,437.2 tok/s** | **2.41 s** | 40.8 tok/s | 52.8% | 23.74 GiB | 0.0 MiB |
| 13,940 | **1,537.1 tok/s** | **9.07 s** | 66.6 tok/s | 52.8% | 24.38 GiB | 0.0 MiB |
| 27,936 | **1,557.3 tok/s** | **17.94 s** | 58.2 tok/s | 52.8% | 24.94 GiB | 0.0 MiB |
| 56,126 | **1,584.7 tok/s** | **35.42 s** | 52.4 tok/s | 52.5% | 26.06 GiB | 0.0 MiB |
| 103,602 | **1,532.4 tok/s** | **67.61 s** | 59.4 tok/s | 53.5% | 28.14 GiB | 0.0 MiB |

---

## Quantization Quality & Cross-Engine Fidelity (Full-Vocabulary KLD & Perplexity)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-summary-dark.png">
    <img src="docs/kld-summary-light.png" alt="Full-vocabulary KL divergence Pareto curve, Qwen3.5-9B BF16 metrics, Qwen4-35B-A3B 8-bit MoE KLD, and Cross-Engine Fidelity vs Apple MLX." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Animated full-vocabulary KL divergence, top-5/top-1 agreement, and warm decode throughput across --quant formats against Apple MLX BF16 on Qwen3.5-9B-MLX-bf16." width="800">
  </picture>
</p>

All KLD tables below are measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 261 next-token full-vocabulary probability distributions (`log_softmax` in `f64`). By default, routers/gates, hyperconnection mixers, PLE, QSA indexers, `.mtp.` layers, routed experts, and `lm_head` (under 4-bit formats) remain at native checkpoint precision.

### 1. True Unquantized BF16 Reference (`mlx-community/Qwen3.5-9B-MLX-bf16`)

Reference distribution $P$ = **Apple MLX (`mlx 0.32.5`) BF16** step-by-step logits on the exact same unquantized BF16 checkpoint (`PPL = 8.943`, `26.2 tok/s`). Warm decode throughput measured via `inferrax serve` (128 output tokens, greedy). (`mlx-rs` `qwen3-5-35b-mlx` rejects unquantized BF16 checkpoints.)

| Format (`--quant`) | Weight RAM | Peak Phys | Warm Decode | Mean KLD (vs MLX BF16) | Mean KLD (vs inferrax BF16) | p95 / Max KLD (vs MLX) | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple MLX BF16 *(ref)* | - | - | 26.2 tok/s | `0.00000` | - | `0.00000` / `0.00000` | 100.0% / 100.0% | 8.943 |
| `native` *(BF16, default)* | 14.79 GiB | 15.20 GiB | 27.1 tok/s | `0.00043` | `0.00000` | `0.00123` / `0.00571` | 98.5% / 100.0% | 8.958 |
| `int8-row` | 7.41 GiB | 8.79 GiB | 54.3 tok/s | `0.00138` | `0.00095` | `0.00452` / `0.01154` | 98.5% / 100.0% | 8.996 |
| `mxfp8` | 7.64 GiB | 9.04 GiB | 56.1 tok/s | `0.00415` | `0.00385` | `0.01372` / `0.04700` | 98.1% / 100.0% | 9.009 |
| `nvfp4` *(native `lm_head`)* | 5.54 GiB | 5.92 GiB | **71.1 tok/s** | `0.04895` | `0.04945` | `0.14695` / `0.75115` | 90.8% / 99.6% | 9.195 |
| `mxfp4` *(native `lm_head`)* | 5.33 GiB | 5.71 GiB | 65.8 tok/s | `0.07928` | `0.07837` | `0.29681` / `0.67429` | 88.9% / 100.0% | 10.060 |
| `int4-row` *(native `lm_head`)* | 5.14 GiB | 5.52 GiB | 65.6 tok/s | `0.24249` | `0.24209` | `0.82820` / `4.91569` | 79.7% / 96.9% | 11.890 |

### 2. 8-Bit MoE Reference (`lmstudio-community/Qwen4-35B-A3B-MLX-8bit`)

Reference distribution $P$ = **`lmstudio-community/Qwen4-35B-A3B-MLX-8bit`** unmodified (`native`, `PPL = 5.693`, `expert_cache = 20480 MiB`). The final row evaluates the separate offline 4-bit checkpoint (`lmstudio-community/Qwen4-35B-A3B-MLX-4bit`, where routed experts, PLE, and attention are all 4-bit) against the same 8-bit reference logits.

| Checkpoint & Format (`--quant`) | Shared RAM | Mean KLD | p95 KLD | Max KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-MLX-8bit` `native` *(ref)* | 2.30 GiB | `0.00000` | `0.00000` | `0.00000` | 100.0% / 100.0% | 5.693 |
| `Qwen4-35B-A3B-MLX-8bit` `int8-row` | 2.20 GiB | `0.04691` | `0.13932` | `2.81578` | 93.1% / 99.6% | 5.740 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp8` | 2.25 GiB | `0.05308` | `0.11204` | `4.05190` | 93.1% / 99.2% | 5.836 |
| `Qwen4-35B-A3B-MLX-8bit` `nvfp4` *(native `lm_head`)* | 1.71 GiB | `0.09119` | `0.31764` | `4.30744` | 85.4% / 98.9% | 5.916 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp4` *(native `lm_head`)* | 1.67 GiB | `0.11194` | `0.42982` | `1.24913` | 85.4% / 98.5% | 5.971 |
| `Qwen4-35B-A3B-MLX-8bit` `int4-row` *(native `lm_head`)* | 1.64 GiB | `0.49209` | `1.98311` | `4.26021` | 75.1% / 92.7% | 7.787 |
| `Qwen4-35B-A3B-MLX-4bit` `native` *(offline 4-bit ckpt)* | 1.24 GiB | `0.65684` | `2.82442` | `8.12706` | 73.2% / 93.5% | 8.985 |

### 3. Cross-Engine Fidelity on 4-bit Qwen4 (`lmstudio-community/Qwen4-35B-A3B-MLX-4bit` vs Apple MLX)

Both engines load the exact same `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` checkpoint on disk. Here "Apple MLX FP32" and "Apple MLX BF16" refer to Apple MLX's compute/activation dtype when running that 4-bit checkpoint (not an unquantized BF16 model).

| Engine & Config | Mean KLD vs MLX FP32 compute | Top-1 / Top-5 vs MLX FP32 | PPL |
| --- | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5`, step-by-step FP32 compute, ref) | `0.00000` | 100.0% / 100.0% | 8.855 |
| **inferrax** `native` (`--kv-cache fp32`) | **`0.01862`** | **94.3% / 100.0%** | 8.808 |
| **inferrax** `native` (`--kv-cache fp16`, default) | **`0.02029`** | **93.1% / 100.0%** | 8.985 |
| Apple MLX (`mlx 0.32.5`, default batch BF16 compute) | `0.06750` | 90.4% / 100.0% | 8.990 |

Reproduce KLD on any supported checkpoint:

```sh
cargo run --release --locked --example quant_kld -- \
  /path/to/checkpoint native,int8-row,mxfp8,nvfp4,mxfp4,int4-row 16384
```

---

## How `inferrax` Hosts a 95B-A7B MoE in ~23 GiB (32-36 GiB Macs)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.png">
    <img src="docs/memory-light.png" alt="95B-A7B MoE Memory Residency Breakdown vs 36 GiB M5 Pro GPU Ceiling" width="840">
  </picture>
</p>

A 95B-A7B MoE checkpoint takes **46.55 GiB** on disk. Full-model loading in Apple MLX peaks at `42.62 GiB` (`+5.2 GiB` swap on a 64 GiB M5 Max) and cannot fit in the GPU wired budget of 24-36 GiB Macs.

`inferrax` holds the same 95B checkpoint inside **23.19 GiB** (or **20.32 GiB** in tight mode) with **zero swap** using four mechanisms:

1. **Bounded Selective MoE Expert Residency (SLRU Slab Pool)**: SafeTensors shards are `mmap`-ed read-only without eagerly loading experts. Metal evaluates the router and fetches only missing `top_k` expert planes (`10 / 512` per layer = `1.95%`) into fixed-size Metal slabs managed by a segmented LRU (SLRU) policy. Across interactive coding/chat sessions, ~19-21 GiB of experts stay hot while >50% of the checkpoint stays on SSD.
2. **Overlapped Selected-Only Prefetch**: during prefill, each MoE layer dispatches a ~0.8 ms router pass, schedules multi-threaded reads for only missing experts, and overlaps that I/O with GPU attention and shared FFN execution.
3. **Optional On-Load Shared Weight Quantization (`--quant`)**: non-routed shared projections shrink from `4.31 GiB` (`native`) to `2.67 GiB` (`mxfp4`) while speeding up shared GEMV decode. Users prioritizing minimal KLD can keep `--quant native` (default) or `--quant int8-row`.
4. **FP16 KV Cache + Bounded Rolling Prefix Snapshots**: full-attention KV caches use FP16 (`--kv-cache fp16`), and prefix snapshots clone only fixed-size recurrent states (`~32 MiB`/snapshot).

**23.19 GiB Memory Breakdown (`--quant mxfp4 --expert-cache-mib 19456`):**

| Component | Resident Memory |
| --- | ---: |
| Shared weights (`MXFP4`) + native MTP/router layers | 2.27 GiB |
| Bounded SLRU MoE expert slab pool (hard cap) | 19.00 GiB |
| FP16 KV cache + GDP recurrent states + Metal arenas + runtime | 1.92 GiB |
| **Total Peak Physical Footprint** | **23.19 GiB** *(0 B swap)* |

```sh
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 \
  --expert-cache-mib 19456 \
  --max-model-len 131072 \
  --cc 4
```

---

## `llama.cpp` Comparison

Why `llama.cpp` (`2.89.0`, commit `b4db4eb`) is not directly timed in the tables above:
1. **Checkpoint format**: `llama.cpp` requires GGUF rather than MLX SafeTensors; the tested checkpoints above are MLX SafeTensors.
2. **Architecture coverage**: `llama.cpp` `b4db4eb` supports `qwen4exp` (GGUF only) and does not yet implement `mistral_large5`.
3. **Residency model**: `llama.cpp` relies on OS `mmap` / full-model residency rather than a bounded SLRU GPU expert slab pool with selective plane loading.

For GGUF checkpoints, [`benchmarks/compare.py`](benchmarks/compare.py) includes a `llama` subcommand that times `llama-server` over the same OpenAI SSE loop and measures `/usr/bin/time -l` peak physical footprint:

```sh
python3 benchmarks/compare.py llama \
  --llama-server /path/to/llama-server \
  --gguf /path/to/model.gguf
```

### Feature & Architecture Matrix

| Capability | `inferrax` | `mlx-rs` (`OminiX-MLX`) | Apple MLX (`mlx-lm` / `omlx`) | `llama.cpp` (Metal) |
| --- | --- | --- | --- | --- |
| Runtime language / deps | Rust + native Metal (no Python/MLX) | Rust bindings over `mlx-c` / Metal | Python + C++ / Metal | C++ / Metal |
| Checkpoint format | MLX SafeTensors + pre-packed `.rax` + direct HF Hub pull/push | MLX SafeTensors | MLX SafeTensors | GGUF |
| Bounded selective MoE GPU cache | **Yes (SLRU slab pool + overlapped I/O)** | SSD PLE offload only (full experts in RAM) | No (full model loaded) | No (mmap / OS paging) |
| Mistral 5 (`mistral_large5`) | **Yes (bounded routed experts + DSA + MTP)** | No | Yes (`omlx`, full load) | No |
| Native VLM image input | **Yes (Qwen4 / Qwen3.5 float ViT + 3D MRoPE)** | Yes (`qwen4-vision`) | Yes (`mlx-vlm`) | Yes (`mmproj`) |
| Metal 4.1 NAX `matmul2d` kernels | **Yes (12 formats + Apple10 native probe)** | Via prebuilt MLX metallib | Partial (select formats) | No |
| On-load weight requantization | **Yes (`int8-row`, `mxfp8`, `nvfp4`, `mxfp4`, etc.)** | Offline conversion | Offline conversion | Offline conversion |
| Built-in speculation | **DFlash2 (MXFP4 tree) + native DSpark/MTP** | Qwen4 1-layer MTP | Draft model / oMLX MTP | Draft model |
| Concurrent prefix sharing | **GPU blit-clone + cold coalescing + multimodal hash** | Single-stream CLI example | Exact prefix KV cache | Slot prompt cache |
| APIs, HUD & agent launchers | **OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic + HUD + `launch` (`xerxes`, `hermes`, `claude`, `codex`, `opencode`)** | Separate apps | Separate servers (`omlx` / LM Studio) | Built-in `llama-server` |
