use super::*;
use half::{bf16, f16};
use serde_json::json;
use std::{collections::HashMap, fs, path::PathBuf};

const D: usize = 64;
const H: usize = 16;
const F: usize = 128;
const VOCAB: usize = 80;
const IDS: &[u32] = &[1, 3, 7, 2, 5, 4, 0, 9, 10, 3, 14];

fn config() -> Value {
    json!({"model_type":"lfm3","hidden_size":D,"intermediate_size":F,"vocab_size":VOCAB,
        "num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":H,
        "norm_eps":1e-5,"use_sandwich_norm":true,"conv_bias":false,"conv_L_cache":7,
        "tie_word_embeddings":true,"sliding_window":3,"max_position_embeddings":512,
        "layer_types":["conv","sliding_attention","conv","full_attention"],
        "rope_parameters":{"full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0,"rope_type":"default"},
                           "sliding_attention":{"rope_theta":10000,"rope_type":"default"}}})
}

#[test]
fn validates_lfm3_17b_schedule_and_rotary_tables() {
    let mut t = config();
    for (name, n) in [
        ("hidden_size", 2048),
        ("intermediate_size", 7680),
        ("num_hidden_layers", 24),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 4),
        ("head_dim", 128),
        ("vocab_size", 128000),
        ("sliding_window", 256),
        ("max_position_embeddings", 262144),
    ] {
        t[name] = json!(n);
    }
    t["layer_types"] = json!([
        "conv",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv"
    ]);
    let cfg = Config::parse(&t).unwrap();
    assert_eq!(
        cfg.layer_types.iter().filter(|&&k| k == Kind::Conv).count(),
        13
    );
    let global: Vec<_> = cfg
        .layer_types
        .iter()
        .enumerate()
        .filter_map(|(i, &kind)| (kind == Kind::FullAttention).then_some(i))
        .collect();
    assert_eq!(global, [2, 6, 10, 14, 18, 22]);
    for field in [
        "/layer_types/2",
        "/rope_parameters/full_attention/partial_rotary_factor",
        "/conv_bias",
        "/tie_word_embeddings",
        "/use_sandwich_norm",
    ] {
        let mut bad = t.clone();
        *bad.pointer_mut(field).unwrap() = Value::Null;
        assert!(Config::parse(&bad).is_err(), "{field}");
    }
}

fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let (i, error) = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(
        error <= tol,
        "index {i}: got {}, expected {}, max error {error}",
        got[i],
        want[i]
    );
}

#[test]
fn short_conv_isolates_channels_and_sequences() {
    let g = Linear::new().unwrap();
    let kernel = upload(
        &g,
        &[1., 2., 3., 4., 5., 6., 7., 0., 0., 0., 0., 0., 0., 1.],
    )
    .unwrap();
    let a = upload(&g, &[0.; 12]).unwrap();
    let b = upload(&g, &[0.; 12]).unwrap();
    let run = |history: &OpsBuffer, values: &[f32]| {
        let raw = upload(
            &g,
            &values
                .iter()
                .flat_map(|&x| [1., 2., 1., 3., x, x])
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let out = upload(&g, &vec![0.; values.len() * 2]).unwrap();
        let mut tape = OpsTape::default();
        tape.lfm3_conv(
            raw.as_buf(),
            kernel.as_buf(),
            history.as_buf(),
            out.as_buf(),
            values.len(),
            2,
            0,
            false,
        );
        tape.execute(&g, &[]).unwrap();
        out.as_slice::<f32>(2 * values.len()).to_vec()
    };
    assert_eq!(run(&a, &[1., 2.]), [7., 6., 20., 12.]);
    assert_eq!(run(&b, &[3.]), [21., 18.]);
    assert_eq!(run(&a, &[3.]), [38., 18.]);
    assert_eq!(run(&b, &[4., 5.]), [46., 24., 74., 30.]);
}

#[test]
fn partial_rotary_uses_full_stride_and_head_gate_broadcasts() {
    let gpu = Linear::new().unwrap();
    for (theta, pairs) in [(1e6f32, 32), (1e4, 64)] {
        for pos in [1000, 262143] {
            let mut rope = Rotary::new(&gpu, 128, pairs == 64).unwrap();
            rope.fill(pos, 1);
            let mut v = vec![0.; 256];
            v[31] = 1.;
            v[32] = 2.;
            v[97] = 3.;
            v[128] = 4.;
            let buf = upload(&gpu, &v).unwrap();
            let gate = upload(&gpu, &[0., 3f32.ln()]).unwrap();
            let mut t = OpsTape::default();
            t.qk_norm_rope_table(
                buf.as_buf(),
                None,
                false,
                None,
                1,
                2,
                128,
                pos,
                1e-5,
                0.,
                Some(rope.table.as_buf()),
            );
            t.sigmoid_gate_mul(buf.as_buf(), gate.as_buf(), 256, 128);
            t.execute(&gpu, &[]).unwrap();
            for (i, head) in v.chunks_mut(128).enumerate() {
                for j in 0..pairs {
                    let (s, c) = (pos as f32 * (1. / theta.powf(j as f32 / 64.))).sin_cos();
                    let (a, b) = (head[j], head[j + 64]);
                    head[j] = a * c - b * s;
                    head[j + 64] = b * c + a * s;
                }
                for x in head {
                    *x *= if i == 0 { 0.5 } else { 0.75 };
                }
            }
            close(buf.as_slice(256), &v, 0.00002);
        }
    }
}

struct Fixture {
    root: PathBuf,
    weights: HashMap<String, Vec<f32>>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Fixture {
    fn new(format: &str, loops: bool) -> Self {
        Self::with_loopres_key(format, loops.then_some("loopres.weight"))
    }

    fn with_loopres_key(format: &str, loopres: Option<&str>) -> Self {
        let loops = loopres.is_some();
        let root = std::env::temp_dir().join(format!(
            "inferrax-lfm3-{}-{format}-{loops}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&root).unwrap();
        let mut t = config();
        let bits = match format {
            "q4" => 4,
            "q8" => 8,
            _ => 0,
        };
        if bits > 0 {
            t["quantization"] = json!({"bits":bits,"group_size":64,"mode":"affine"});
        }
        if loops {
            t["temper_loop_passes"] = json!(3);
        }
        let mut header = serde_json::Map::new();
        let mut bytes = Vec::new();
        let mut weights = HashMap::new();
        let mut insert = |name: String, dtype: &str, shape: &[usize], data: Vec<u8>| {
            let begin = bytes.len();
            bytes.extend_from_slice(&data);
            header.insert(
                name,
                json!({"dtype":dtype,"shape":shape,"data_offsets":[begin,bytes.len()]}),
            );
        };
        let mut seed = 76u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 24
        };
        let mut put = |base: &str, shape: &[usize]| {
            let len = shape.iter().product::<usize>();
            let name = if base == "loopres" {
                loopres.unwrap().to_owned()
            } else {
                format!("{base}.weight")
            };
            let mut values = Vec::new();
            if bits > 0 && shape.len() == 2 && base != "loopres" {
                let cols = shape[1];
                let mut packed = Vec::new();
                let mut scales = Vec::new();
                let mut biases = Vec::new();
                for i in 0..len / 64 {
                    let scale = bf16::from_f32((0.2 + 0.03 * (i % 3) as f32) / (1 << bits) as f32);
                    let bias = bf16::from_f32(-scale.to_f32() * ((1 << bits) - 1) as f32 * 0.5);
                    scales.extend(scale.to_le_bytes());
                    biases.extend(bias.to_le_bytes());
                    for _ in 0..64 * bits / 32 {
                        let mut word = 0u32;
                        for j in 0..32 / bits {
                            let q = random() >> (8 - bits);
                            values.push(q as f32 * scale.to_f32() + bias.to_f32());
                            word |= q << (j * bits);
                        }
                        packed.extend(word.to_le_bytes());
                    }
                }
                insert(name, "U32", &[shape[0], cols * bits / 32], packed);
                insert(
                    format!("{base}.scales"),
                    "BF16",
                    &[shape[0], cols / 64],
                    scales,
                );
                insert(
                    format!("{base}.biases"),
                    "BF16",
                    &[shape[0], cols / 64],
                    biases,
                );
            } else {
                let dtype = if format == "fp16" { "F16" } else { "BF16" };
                let mut data = Vec::new();
                for _ in 0..len {
                    let u = random() as f32 / 128. - 1.;
                    let x = match shape.len() {
                        1 => 0.85 + 0.3 * u,
                        3 => 0.55 * u,
                        _ => 0.125 * u,
                    };
                    if dtype == "F16" {
                        let v = f16::from_f32(x);
                        values.push(v.to_f32());
                        data.extend(v.to_le_bytes());
                    } else {
                        let v = bf16::from_f32(x);
                        values.push(v.to_f32());
                        data.extend(v.to_le_bytes());
                    }
                }
                insert(name, dtype, shape, data);
            }
            weights.insert(base.to_owned(), values);
        };
        put(HEAD, &[VOCAB, D]);
        put("model.embedding_norm", &[D]);
        if loops {
            put("loopres", &[44, D]);
        }
        for i in 0..4 {
            let p = format!("model.layers.{i}");
            for name in [
                "operator_norm",
                "post_operator_norm",
                "ffn_norm",
                "post_ffn_norm",
            ] {
                put(&format!("{p}.{name}"), &[D]);
            }
            for (name, shape) in [("w1", [F, D]), ("w3", [F, D]), ("w2", [D, F])] {
                put(&format!("{p}.feed_forward.{name}"), &shape);
            }
            if i % 2 == 0 {
                put(&format!("{p}.conv.in_proj"), &[3 * D, D]);
                put(&format!("{p}.conv.out_proj"), &[D, D]);
                put(
                    &format!("{p}.conv.conv"),
                    if i == 0 { &[D, 1, 7] } else { &[D, 7, 1] },
                );
            } else {
                for (name, rows) in [
                    ("q_proj", D),
                    ("k_proj", H * 2),
                    ("v_proj", H * 2),
                    ("gate_proj", 4),
                    ("o_proj", D),
                ] {
                    put(&format!("{p}.self_attn.{name}"), &[rows, D]);
                }
                for name in ["q_norm", "k_norm"] {
                    put(&format!("{p}.self_attn.{name}"), &[H]);
                }
            }
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend(h);
        file.extend(bytes);
        fs::write(root.join("config.json"), t.to_string()).unwrap();
        fs::write(root.join("model.safetensors"), file).unwrap();
        Self { root, weights }
    }
    fn open(&self) -> Checkpoint {
        // SAFETY: the fixture is complete and immutable until the checkpoint drops.
        unsafe { Checkpoint::open(&self.root) }.unwrap()
    }
}

#[test]
fn prefill_matches_independent_decode_across_chunks() {
    let f = Fixture::new("bf16", false);
    let ck = f.open();
    let mut d = ck.decoder().unwrap();
    let logits = d.prefill(IDS).unwrap();
    let mut step = ck.decoder().unwrap();
    let mut last = vec![];
    for &id in IDS {
        last = step.step(id).unwrap();
    }
    close(&logits, &last, 0.001);
    let mut chunk = ck.decoder().unwrap();
    chunk.advance(&IDS[..5]).unwrap();
    close(&logits, &chunk.prefill(&IDS[5..]).unwrap(), 0.001);
    assert_eq!(
        ck.decoder().unwrap().greedy(IDS).unwrap(),
        crate::greedy_token(&logits).unwrap()
    );
    assert_eq!(ck.eos_ids(), &[124900]);
    assert!(!ck.is_eos(124902));
    let mut limited = ck.decoder_with_max_model_len(Some(2)).unwrap();
    assert!(limited.prefill(IDS).is_err());
    assert!(limited.step(VOCAB as u32).is_err());
    assert_eq!(limited.position(), Some(0));
}

// Scalar reference with no caches, packing or Metal primitives. Keep every
// sublayer output so even the LoopRes source selection is independent.
fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = x.to_vec();
    for row in out.chunks_mut(d) {
        let rms = (dot(row, row) / d as f32 + 1e-5).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v = *v / rms * g;
        }
    }
    out
}
fn add(mut x: Vec<f32>, y: &[f32]) -> Vec<f32> {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
    x
}
fn linear(x: &[f32], w: &[f32], cols: usize) -> Vec<f32> {
    x.chunks_exact(cols)
        .flat_map(|r| w.chunks_exact(cols).map(move |row| dot(r, row)))
        .collect()
}
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v = (*v - max).exp();
    }
    let sum = x.iter().sum::<f32>();
    for v in x {
        *v /= sum;
    }
}
impl Fixture {
    fn branch(&self, x: &[f32], i: usize, ffn: bool) -> Vec<f32> {
        let w = |name: &str| self.weights[&format!("model.layers.{i}.{name}")].as_slice();
        let x = norm(x, w(if ffn { "ffn_norm" } else { "operator_norm" }));
        let y = if ffn {
            let mut gate = linear(&x, w("feed_forward.w1"), D);
            let up = linear(&x, w("feed_forward.w3"), D);
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g * u / (1. + (-*g).exp());
            }
            linear(&gate, w("feed_forward.w2"), F)
        } else if i.is_multiple_of(2) {
            let raw = linear(&x, w("conv.in_proj"), D);
            let kernel = w("conv.conv");
            let mut out = vec![0.; x.len()];
            for (t, row) in out.chunks_mut(D).enumerate() {
                for j in 0..D {
                    for lag in 0..=t.min(6) {
                        let a = 3 * (t - lag) * D + j;
                        row[j] += raw[a] * raw[a + 2 * D] * kernel[7 * j + 6 - lag];
                    }
                    row[j] *= raw[(3 * t + 1) * D + j];
                }
            }
            linear(&out, w("conv.out_proj"), D)
        } else {
            let sliding = i == 1;
            let rotate = |name: &str, heads: usize| {
                let mut z = norm(
                    &linear(&x, w(&format!("self_attn.{name}_proj")), D),
                    w(&format!("self_attn.{name}_norm")),
                );
                let theta: f32 = if sliding { 1e4 } else { 1e6 };
                for (idx, head) in z.chunks_mut(H).enumerate() {
                    for j in 0..if sliding { H / 2 } else { H / 4 } {
                        let angle = (idx / heads) as f32 / theta.powf((2 * j) as f32 / H as f32);
                        let (s, c) = angle.sin_cos();
                        let (a, b) = (head[j], head[j + H / 2]);
                        head[j] = a * c - b * s;
                        head[j + H / 2] = a * s + b * c;
                    }
                }
                z
            };
            let q = rotate("q", 4);
            let mut k = rotate("k", 2);
            let mut v = linear(&x, w("self_attn.v_proj"), D);
            for el in k.iter_mut().chain(&mut v) {
                *el = f16::from_f32(*el).to_f32();
            }
            let gate = linear(&x, w("self_attn.gate_proj"), D);
            let mut out = vec![0.; x.len()];
            for (idx, head) in out.chunks_mut(H).enumerate() {
                let t = idx / 4;
                let start = if sliding { t.saturating_sub(2) } else { 0 };
                let offset = |r: usize| (2 * r + idx % 4 / 2) * H;
                let mut scores: Vec<_> = (start..=t)
                    .map(|r| dot(&q[idx * H..][..H], &k[offset(r)..][..H]) / (H as f32).sqrt())
                    .collect();
                softmax(&mut scores);
                for (r, prob) in (start..=t).zip(scores) {
                    for j in 0..H {
                        head[j] += prob * v[offset(r) + j] / (1. + (-gate[idx]).exp());
                    }
                }
            }
            linear(&out, w("self_attn.o_proj"), D)
        };
        norm(
            &y,
            w(if ffn {
                "post_ffn_norm"
            } else {
                "post_operator_norm"
            }),
        )
    }

    fn reference(&self) -> Vec<f32> {
        let embed = &self.weights[HEAD];
        let mut x: Vec<_> = IDS
            .iter()
            .flat_map(|&id| embed[id as usize * D..][..D].iter().copied())
            .collect();
        let block = |i, x: Vec<f32>| {
            let mid = add(self.branch(&x, i, false), &x);
            add(self.branch(&mid, i, true), &mid)
        };
        x = block(0, x);
        if let Some(phi) = self.weights.get("loopres") {
            let mut nodes = vec![x];
            // Two one-layer blocks per pass, then the coda reads passes 2 and 3.
            let sources: &[&[usize]] = &[
                &[0],
                &[0, 1],
                &[0, 2],
                &[0, 2, 3],
                &[0, 2, 4],
                &[0, 2, 4, 5],
                &[0, 2, 4, 6],
                &[0, 2, 4, 6, 7],
                &[0, 6, 8],
                &[0, 6, 8, 9],
                &[0, 6, 8, 10],
                &[0, 6, 8, 10, 11],
                &[0, 6, 8, 10, 12],
            ];
            let row = |i: usize| &phi[i * D..][..D];
            for (j, &ids) in sources.iter().enumerate() {
                let mut input = vec![0.; nodes[0].len()];
                let g = row(39 + if j == 12 { 4 } else { j % 4 });
                for (t, y) in input.chunks_mut(D).enumerate() {
                    let node = |i: usize| &nodes[i][t * D..][..D];
                    let mut scores: Vec<_> = ids
                        .iter()
                        .map(|&i| {
                            let v = node(i);
                            let rms = (dot(v, v) / D as f32 + 1e-6).sqrt();
                            let key: Vec<_> = (0..D).map(|k| v[k] * g[k] / rms).collect();
                            dot(row(13 + 2 * j), row(i)) + dot(row(14 + 2 * j), &key)
                        })
                        .collect();
                    softmax(&mut scores);
                    for (&i, p) in ids.iter().zip(scores) {
                        #[expect(clippy::needless_range_loop)]
                        for k in 0..D {
                            y[k] += node(i)[k] * p;
                        }
                    }
                }
                if j == 12 {
                    nodes.push(input);
                    break;
                }
                let mut z = self.branch(&input, 1 + j % 4 / 2, j % 2 == 1);
                if j % 2 == 1 {
                    z = add(z, &nodes[j]);
                }
                nodes.push(z);
            }
            x = nodes.pop().unwrap();
        } else {
            x = block(2, block(1, x));
        }
        x = block(3, x);
        let last = norm(&x[x.len() - D..], &self.weights["model.embedding_norm"]);
        linear(&last, embed, D)
    }
}

#[test]
fn sandwich_norm_gqa_swiglu_and_tied_head_match_scalar_reference() {
    for format in ["fp16", "bf16"] {
        let f = Fixture::new(format, false);
        let ck = f.open();
        close(
            &ck.decoder().unwrap().prefill(IDS).unwrap(),
            &f.reference(),
            0.002,
        );
    }
}

#[test]
fn mlx_affine_q4_and_q8_match_dequantized_reference_and_rax() {
    for format in ["q4", "q8"] {
        let f = Fixture::new(format, false);
        let ck = f.open();
        let want = f.reference();
        close(
            &ck.row(HEAD, 2).unwrap(),
            &f.weights[HEAD][2 * D..3 * D],
            1e-6,
        );
        let got = ck.decoder().unwrap().prefill(IDS).unwrap();
        close(&got, &want, 0.008);
        let path = f.root.join("fixture.rax");
        crate::rax::pack_checkpoint(&f.root, &path, &Default::default(), None).unwrap();
        // SAFETY: immutable pack output inside the fixture.
        let packed = unsafe { Checkpoint::open(&path) }.unwrap();
        assert_eq!(packed.eos_ids(), &[124900]);
        close(&packed.decoder().unwrap().prefill(IDS).unwrap(), &got, 1e-5);
    }
}

#[test]
fn three_pass_loopres_matches_scalar_reads_and_decode() {
    let f = Fixture::new("bf16", true);
    let ck = f.open();
    assert_eq!(ck.num_layer_visits(), 8);
    let want = f.reference();
    close(&ck.decoder().unwrap().prefill(IDS).unwrap(), &want, 0.003);
    let mut dec = ck.decoder().unwrap();
    dec.advance(&IDS[..IDS.len() - 1]).unwrap();
    close(&dec.step(*IDS.last().unwrap()).unwrap(), &want, 0.003);
}

#[test]
fn temper_model_loopres_survives_quantized_pack() {
    let f = Fixture::with_loopres_key("bf16", Some("model.loopres.weight"));
    let ck = f.open();
    let want = f.reference();
    close(&ck.decoder().unwrap().prefill(IDS).unwrap(), &want, 0.003);

    let path = f.root.join("loop.rax");
    let opts = crate::rax::PackOptions {
        quant: Some(crate::quant::QuantFormat::Int8Affine),
        min_cols: D,
        min_rows: 1,
        ..Default::default()
    };
    let report = crate::rax::pack_checkpoint(&f.root, &path, &opts, None).unwrap();
    assert!(report.prepacked_tensors > 0);
    // SAFETY: immutable pack output inside the fixture.
    let packed = unsafe { Checkpoint::open(&path) }.unwrap();
    assert_eq!(
        packed.values("model.loopres.weight").unwrap(),
        ck.values("model.loopres.weight").unwrap()
    );
}

#[test]
fn sliding_ring_wrap_and_full_kv_growth_survive_chunk_boundaries() {
    let f = Fixture::new("fp16", false);
    let ck = f.open();
    let ids: Vec<_> = IDS.iter().copied().cycle().take(274).collect();
    let want = ck.decoder().unwrap().prefill(&ids).unwrap();
    let mut dec = ck.decoder().unwrap();
    for chunk in ids[..273].chunks(29) {
        dec.advance(chunk).unwrap();
    }
    close(&dec.step(ids[273]).unwrap(), &want, 0.002);
    assert_eq!(dec.position(), Some(274));
}

#[test]
fn eagle_draft_rolls_back_rejections_and_preserves_greedy_tokens() {
    check_eagle(false);
    check_eagle(true);
}

fn check_eagle(shared: bool) {
    let f = Fixture::new("bf16", true);
    let mut ck = f.open();
    let path = f.root.join("draft.rax");
    let mut writer = crate::rax::RaxWriter::create(&path).unwrap();
    writer.set_config(
        json!({"model_type":"temper_eagle","vocab_size":VOCAB,"hidden_size":D,
        "shared_target":shared,"target_hidden_size":D,"num_hidden_layers":1,"block_size":1,"tap_layers":[0,1,3]}),
    );
    let mut tensors = vec![
        ("fusion", vec![D, 3 * D]),
        ("norm", vec![D]),
        ("layers.0.post_attention_layernorm", vec![D]),
        ("layers.0.mlp.gate_proj", vec![F, D]),
        ("layers.0.mlp.up_proj", vec![F, D]),
        ("layers.0.mlp.down_proj", vec![D, F]),
    ];
    if shared {
        tensors.extend([("embed_proj", vec![D, D]), ("head_proj", vec![D, D])]);
    } else {
        tensors.push(("embed_tokens", vec![VOCAB, D]));
    }
    for (name, shape) in tensors {
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .flat_map(|i| {
                // An identity embedding and a small nonzero projection make the
                // pending token win every draft step, independently of target IDs.
                let v = if shape.len() == 1 || matches!(name, "embed_tokens" | "embed_proj" | "head_proj") && i / D == i % D {
                    1f32
                } else if name == "fusion" {
                    0.0001
                } else {
                    0.
                };
                v.to_le_bytes()
            })
            .collect();
        writer
            .add_raw_tensor(
                &format!("{name}.weight"),
                safetensors::Dtype::F32,
                &shape,
                &data,
            )
            .unwrap();
    }
    writer.finish().unwrap();
    // SAFETY: immutable draft export retained for the duration of this test.
    ck.attach_temper_eagle(unsafe { Checkpoint::open(&path) }.unwrap())
        .unwrap();
    let mut reference = ck.decoder().unwrap();
    let anchor = reference.greedy(IDS).unwrap();
    let next = reference.greedy(&[anchor]).unwrap();
    let correction = reference.greedy(&[next]).unwrap();
    let bonus = reference.greedy(&[correction]).unwrap();
    let mut d = ck.decoder().unwrap();
    d.enable_mtp().unwrap();
    assert_eq!(d.greedy(IDS).unwrap(), anchor);
    let proposed = d.propose_mtp(7, 3).unwrap();
    if shared {
        assert_eq!(proposed.len(), 3);
        assert!(proposed.iter().all(|&id| (id as usize) < VOCAB));
    } else {
        assert_eq!(proposed, vec![7; 3]);
    }
    let wrong = (correction + 1) % VOCAB as u32;
    assert_eq!(
        d.verify_greedy(anchor, &[next, wrong]).unwrap(),
        [next, correction]
    );
    assert_eq!(d.position(), Some(IDS.len() + 2));
    assert_eq!(d.greedy(&[correction]).unwrap(), bonus);
    let mut scheduler = crate::scheduler::Scheduler::with_lookahead(&ck, 1, 16, 2).unwrap();
    scheduler.submit("test", IDS.to_vec(), 4).unwrap();
    let mut result = vec![];
    while !scheduler.is_empty() {
        for e in scheduler.tick().unwrap() {
            assert_eq!(e.error, None);
            result.extend(e.token);
        }
    }
    assert_eq!(result, [anchor, next, correction, bonus]);
}

#[test]
fn demandkv_hybrid_decode_dense_sparse_and_off() {
    let f = Fixture::new("fp16", false);
    let mut ck = f.open();
    let ids: Vec<_> = IDS.iter().copied().cycle().take(392).collect();
    let decode = |c: &Checkpoint| {
        let mut dec = c.decoder().unwrap();
        let mut rows = vec![dec.prefill(&ids[..387]).unwrap()];
        for &id in &ids[387..] {
            rows.push(dec.step(id).unwrap());
        }
        rows.concat()
    };
    let reference = decode(&ck);
    for budget in [512, 336] {
        ck.set_demandkv(Some(crate::demandkv::Config {
            budget,
            cold_dir: Some(f.root.join("cold")),
            router: None,
        }))
        .unwrap();
        let got = decode(&ck);
        close(&got[..VOCAB], &reference[..VOCAB], 0.0002);
        let err = got
            .iter()
            .zip(&reference)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        eprintln!("LFM3 DemandKV budget={budget} max logit error={err:.9}");
        close(&got, &reference, if budget == 512 { 0.0002 } else { 0.05 });
        assert!(fs::read_dir(f.root.join("cold")).unwrap().next().is_none());
    }
    ck.set_demandkv(None).unwrap();
    assert_eq!(decode(&ck), reference);
}

#[test]
fn demandkv_warm_prefix_transfers_hybrid_state_and_cold_map() {
    let f = Fixture::new("fp16", false);
    let mut c = f.open();
    c.set_demandkv(Some(crate::demandkv::Config {
        cold_dir: Some(f.root.join("pages")),
        ..Default::default()
    }))
    .unwrap();
    let ids: Vec<_> = IDS.iter().copied().cycle().take(271).collect();
    let mut sched = crate::scheduler::Scheduler::new(&c, 1, 512).unwrap();
    sched.set_prefix_cache_capacity(2);
    for (id, n, hit) in [("first", 263, 0), ("second", 271, 263)] {
        let prompt = ids[..n].to_vec();
        let expected = c.decoder().unwrap().greedy(&prompt).unwrap();
        assert_eq!(sched.submit_with_cache(id, prompt, 1).unwrap(), hit);
        let mut got = Vec::new();
        while !sched.is_empty() {
            for event in sched.tick().unwrap() {
                assert!(event.error.is_none(), "{:?}", event.error);
                got.extend(event.token);
            }
        }
        assert_eq!(got, [expected]);
    }
    assert_eq!(sched.prefix_cache_stats().cached_tokens_read, 263);
    let mut changed = ids;
    changed[259] += 1;
    changed.push(4);
    assert_eq!(sched.submit_with_cache("changed", changed, 1).unwrap(), 0);
}

#[test]
fn demandkv_loads_and_validates_calibrated_router_before_decode() {
    let f = Fixture::new("fp16", false);
    let mut c = f.open();
    let router = f.root.join("router.json");
    let config = crate::demandkv::Config {
        budget: 336,
        router: Some(router.clone()),
        cold_dir: None,
    };
    let mut json = json!({"layers":[{
        "q":vec![0.;4*32*H],"kv":vec![0.;2*32*2*H],
        "planes":vec![[1.,0.];64],"gamma":vec![0.25;4],"decay":vec![[0.;4];4]
    }],"distortion":[[1.,0.5,0.]]});
    fs::write(&router, json.to_string()).unwrap();
    c.set_demandkv(Some(config.clone())).unwrap();
    fs::remove_file(&router).unwrap();
    let mut dec = c.decoder().unwrap();
    dec.advance(&vec![1; 341]).unwrap();
    assert!(dec.step(2).unwrap().iter().all(|x| x.is_finite()));
    assert!(dec.verify_greedy(1, &[2]).is_err());
    assert_eq!(dec.position(), Some(342));
    drop(dec);
    json["layers"][0]["gamma"] = json!([-1., 1., 1., 1.]);
    fs::write(&router, json.to_string()).unwrap();
    c.set_demandkv(Some(config)).unwrap();
    assert!(c.decoder().err().unwrap().contains("router"));
}

#[test]
fn verification_cursor_survives_consecutive_partial_and_full_windows() {
    let fixture = Fixture::new("bf16", true);
    let ck = fixture.open();
    let mut plain = Lfm3::new(&ck, None).unwrap();
    let mut trial = Lfm3::new(&ck, None).unwrap();
    let mut pos = 0;
    let mut anchor = IDS[0];
    for keep in [1, 2, 6, 7, 16, 15, 1, 3] {
        let mut inputs = vec![anchor];
        let mut expected = Vec::new();
        for j in 0..keep {
            let hidden = plain.forward(&ck, &[inputs[j]], pos + j, false).unwrap();
            let next = ck.greedy_head(HEAD, VOCAB, &[hidden]).unwrap()[0];
            expected.push(next);
            inputs.push(next);
        }
        anchor = inputs.pop().unwrap();
        inputs.resize(VERIFY_ROWS, (anchor + 1) % VOCAB as u32);
        let (actual, replayed) = trial.verify(&ck, &inputs, pos).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(replayed, 0);
        pos += keep;
    }
    let a = plain.forward(&ck, &[anchor], pos, false).unwrap();
    let b = trial.forward(&ck, &[anchor], pos, false).unwrap();
    close(a, b, 0.0001);
}
