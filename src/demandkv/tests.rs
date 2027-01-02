use super::*;

fn shape(d: usize) -> Shape {
    Shape {
        nq: 1,
        nk: 1,
        d,
        pairs: 0,
        stride: d / 2,
        theta: 1e6,
        long: false,
    }
}
fn layer(s: Shape, budget: usize) -> Layer {
    let plan = Plan {
        config: Config {
            budget,
            ..Default::default()
        },
        weights: vec![],
        allocation: Default::default(),
    };
    plan.layers(s, 1, Rc::new(Cell::new(0)))
        .unwrap()
        .pop()
        .unwrap()
}

#[test]
fn int8_2g_size_independent_scales_and_gqa_recall() {
    assert_eq!(size_of::<Index>(), 68);
    let mut x = [0.; 64];
    x[0] = 0.002;
    x[32] = -1000.;
    let packed = Index::pack(&x).unwrap();
    let mut q = [0.; 64];
    q[0] = 1.;
    assert!((packed.dot(&q) - x[0]).abs() < 2e-6);
    q[0] = 0.;
    q[32] = 1.;
    assert!((packed.dot(&q) - x[32]).abs() < 0.5);

    let s = Shape {
        nq: 2,
        pairs: 32,
        stride: 64,
        ..shape(128)
    };
    let mut l = layer(s, 336);
    let mut keys = vec![0.; 1024 * 128];
    let mut query = vec![0.; 256];
    query[0] = 12.;
    query[128 + 2] = 12.;
    // Normalization lets the quieter second subhead recover both its peaks.
    let peaks = [45, 76, 108, 177];
    for (i, p) in peaks.iter().enumerate() {
        keys[(4 * p + i) * 128 + (i / 2) * 2] = if i < 2 { 80. } else { 9. };
    }
    l.append(0, &keys, &vec![0.; keys.len()]).unwrap();
    let selected = l.select(&query, 84).unwrap();
    let ids = &selected.pages[0];
    assert_eq!(ids.len(), 84);
    assert_eq!(&ids[16..20], &peaks);
    assert!((0..16).chain(192..256).all(|p| ids.contains(&p)));
    assert_eq!(size_of_val(l.index[0].as_slice()), 1024 * 68);
}

#[test]
fn calibrated_meaning_uses_values_and_planar_dot_is_translation_invariant() {
    let s = Shape {
        pairs: 16,
        stride: 32,
        ..shape(64)
    };
    let mut w = Weights {
        q: vec![0.; 32 * 64],
        kv: vec![0.; 32 * 128],
        planes: vec![[0.5, -0.75]; 16],
        gamma: vec![2.],
        decay: vec![[1., 2., 3., 4.]],
    };
    w.q[0] = 2.;
    w.kv[0] = 3.;
    w.kv[64] = 1.;
    w.validate(s).unwrap();
    let rotate = |p| {
        let mut x = vec![0.; 64];
        let (sin, cos) = s.angles(p)[0];
        x[0] = cos;
        x[32] = sin;
        x
    };
    let mut v = vec![0.; 64];
    v[0] = 5.;
    let calc = |p| {
        let k = s.project(&rotate(p), Some(&v), 0, &s.angles(p), Some(&w));
        let q = s.project(&rotate(p + 23), None, 0, &s.angles(p + 23), Some(&w));
        assert!((k[0] - 8.).abs() < 1e-5 && (q[0] - 2.).abs() < 1e-5);
        q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>()
    };
    assert!((calc(0) - calc(12345)).abs() < 1e-5);
    assert!((s.logit(1., 0, 0, Some(&w)) - 20.).abs() < 1e-6);
    w.planes.pop();
    assert!(w.validate(s).is_err());
}

#[test]
fn water_filling_convex_envelope_caps_and_ema_conservation() {
    let curves = vec![
        vec![15., 14., 3., 2.],
        vec![8., 4., 3., 2.],
        vec![2., 1., 0.],
    ];
    // The non-convex first curve has marginal gains 6, 6, 1.
    assert_eq!(budget::allocate(336, &curves).unwrap(), [352, 336, 320]);
    assert_eq!(budget::allocate(320, &curves).unwrap(), [320; 3]);
    assert!(budget::allocate(384, &curves).is_err());
    let mut q = Quotas::new(vec![1024; 2]);
    for _ in 0..200 {
        q.observe(0, 0.);
        q.observe(1, 0.5);
        assert_eq!(q.pages.iter().sum::<usize>(), 512);
    }
    assert_eq!(q.pages, [192, 320]);
}

#[test]
fn head_pool_conserves_budget_and_short_tail_does_not_duplicate_pages() {
    let s = Shape {
        nq: 4,
        nk: 2,
        ..shape(8)
    };
    let mut l = layer(s, 336);
    let mut k = vec![0.; 16 * 512];
    for i in 64..96 {
        k[i * 16] = 4.;
    }
    l.append(0, &k, &k).unwrap();
    let sel = l.select(&[1.; 32], 84).unwrap();
    assert_eq!(sel.pages.iter().map(Vec::len).collect::<Vec<_>>(), [86, 82]);
    let mut l = layer(shape(2), 320);
    l.append(0, &[0.; 640], &[1.; 640]).unwrap();
    for pos in 320..328 {
        l.append(pos, &[0.; 2], &[1.; 2]).unwrap();
        let mut out = [0.; 2];
        l.attend(&[0.; 2], &mut out).unwrap();
        assert!((out[0] - 1.).abs() < 1e-5);
        let sel = l.select(&[0.; 2], 80).unwrap();
        assert!(sel.pages[0].windows(2).all(|p| p[0] < p[1]));
    }
}

// Deliberately independent, unshifted FP64 reference on bounded logits.
fn reference(q: &[f32], k: &[f32], v: &[f32], ids: impl Iterator<Item = usize>) -> (Vec<f64>, f64) {
    let d = q.len();
    let mut z = 0.;
    let mut o = vec![0.; d];
    for t in ids {
        let dot: f64 = (0..d).map(|j| q[j] as f64 * k[t * d + j] as f64).sum();
        let prob = (dot / (d as f64).sqrt()).exp();
        z += prob;
        for j in 0..d {
            o[j] += prob * v[t * d + j] as f64;
        }
    }
    for y in &mut o {
        *y /= z;
    }
    (o, z)
}
fn error(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

#[test]
fn fp64_full_sparse_and_section_4_3_tail_residual() {
    let n = 512;
    let q = [2., 0., 0., 0.];
    let mut k = vec![0.; 4 * n];
    let mut v = vec![0.; 4 * n];
    let keep = |i: usize| !(64..256).contains(&i) || (120..136).contains(&i);
    for i in 0..n {
        k[i * 4] = if (120..136).contains(&i) { 2. } else { 0. };
        if keep(i) {
            v[i * 4..][..4].copy_from_slice(&[1., -0.5, 0.25, 0.125]);
        }
    }
    let (full, z) = reference(&q, &k, &v, 0..n);
    let (uncorrected, sel_z) = reference(&q, &k, &v, (0..n).filter(|&i| keep(i)));
    let mut l = layer(shape(4), 336);
    l.append(0, &k, &v).unwrap();
    let mut out = [0.; 4];
    l.prefill.set(n);
    l.attend(&q, &mut out).unwrap();
    let dense_err = error(&out.map(f64::from), &full);
    assert!(dense_err < 5e-6);
    l.prefill.set(0);
    l.attend(&q, &mut out).unwrap();
    let mass = 1. - sel_z / z;
    assert!((tail_mass(sel_z.ln() as f32, z.ln() as f32) as f64 - mass).abs() < 1e-6);
    assert_eq!(tail_mass(5., 4.), 0.);
    let w = (0.5 * mass).min(0.35);
    let eq5: Vec<_> = (0..4)
        .map(|i| {
            let mean = v.iter().skip(i).step_by(4).map(|&x| x as f64).sum::<f64>() / n as f64;
            (1. - w) * uncorrected[i] + w * mean
        })
        .collect();
    let eq_err = error(&out.map(f64::from), &eq5);
    let before = error(&uncorrected, &full);
    let after = error(&out.map(f64::from), &full);
    eprintln!(
        "DemandKV FP64 max abs: dense={dense_err:.9} eq5={eq_err:.9} sparse={before:.9} compensated={after:.9}"
    );
    assert!(eq_err < 0.0001);
    let gpu = crate::linear::Linear::new().unwrap();
    l.decode_host(&gpu, &q, &mut out).unwrap();
    assert!(l.decode.view.is_some());
    let metal_err = error(&out.map(f64::from), &eq5);
    eprintln!("DemandKV Metal vs FP64 sparse compensated max abs={metal_err:.9}");
    assert!(metal_err < 0.0001);
    assert!(after < 0.85 * before);
}

#[test]
fn rolling_prefix_hash_covers_only_complete_blocks_and_chains_parents() {
    let mut ids: Vec<_> = (0..777).collect();
    let a = hashes(&ids);
    assert_eq!(a.len(), 3);
    assert_eq!(a, hashes(&ids[..768]));
    assert!(hashes(&ids[..255]).is_empty());
    ids[256] += 1;
    let b = hashes(&ids);
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
    assert_ne!(a[2], b[2]);
}

#[test]
fn cli_opt_in_paths_guards_and_defaults() {
    use crate::cli::{parse_chat_args, parse_serve_args};
    let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    let off = parse_serve_args(&args("model")).unwrap();
    assert_eq!(
        off,
        parse_serve_args(&args("model --demandkv=false")).unwrap()
    );
    assert!(off.demandkv.is_none());
    assert_eq!(off.temperature, Default::default());
    let opts = args("model --attn-temp-gain=1.25 --attn-temp-auto");
    let serve =
        parse_serve_args(&opts)
            .unwrap()
            .into_server_config("model".into(), "m".into(), None);
    assert_eq!(
        serve.temperature,
        parse_chat_args(&opts).unwrap().temperature
    );
    assert_eq!(
        serve.temperature,
        crate::AttentionTemperature {
            gain: 1.25,
            auto: true
        }
    );
    assert!(serve.demandkv.is_none());
    for bad in ["-1", "0", "NaN", "inf", ""] {
        assert!(parse_serve_args(&args(&format!("model --attn-temp-gain {bad}"))).is_err());
    }
    let a = args(
        "model --demandkv --demandkv-budget 2k --demandkv-cold-dir kv --demandkv-router=weights",
    );
    let serve = parse_serve_args(&a).unwrap();
    let chat = parse_chat_args(&a).unwrap();
    assert!(serve.no_draft && chat.no_draft);
    let config = serve.into_server_config("model".into(), "m".into(), Some("auto".into()));
    assert!(config.draft_dir.is_none());
    assert_eq!(config.demandkv, chat.demandkv);
    assert_eq!(
        config.demandkv.unwrap(),
        Config {
            budget: 2048,
            cold_dir: Some("kv".into()),
            router: Some("weights".into())
        }
    );
    for flags in [
        "--demandkv-budget 336",
        "--demandkv-router x",
        "--demandkv --reframe",
        "--demandkv --draft x",
        "--demandkv --lookahead 1",
        "--demandkv --kv-cache int8",
        "--demandkv --demandkv-budget 319",
        "--demandkv --demandkv-budget 337",
    ] {
        let err = parse_serve_args(&args(&format!("model {flags}"))).unwrap_err();
        assert!(err.contains("--demandkv"), "{flags}: {err}");
    }
}

#[test]
fn prompt_profile_moves_budget_to_sensitive_layer() {
    let n = 512;
    let plan = Plan {
        config: Config {
            budget: 336,
            ..Default::default()
        },
        weights: vec![],
        allocation: Default::default(),
    };
    let prefill = Rc::new(Cell::new(n));
    let mut layers = plan.layers(shape(2), 2, prefill.clone()).unwrap();
    let mut v = vec![0.; n * 2];
    let mut k = v.clone();
    for i in 80..112 {
        k[2 * i] = 1.;
        v[2 * i] = 1.;
    }
    for (i, l) in layers.iter_mut().enumerate() {
        l.append(0, &k, if i == 0 { &v } else { &[0.; 1024] })
            .unwrap();
        l.profile(&[1., 0.]).unwrap();
    }
    assert_eq!(layers[0].quotas.borrow().pages, [88, 80]);
    prefill.set(0);
    for l in &mut layers {
        l.attend(&[1., 0.], &mut [0.; 2]).unwrap();
    }
    assert_eq!(layers[0].hot[0].capacity(), 3 * 88);
    assert_eq!(layers[1].hot[0].capacity(), 3 * 80);
}

#[test]
fn full_rope_and_partial_strides_keep_relative_phase() {
    for s in [
        Shape {
            pairs: 64,
            stride: 64,
            ..shape(128)
        },
        Shape {
            pairs: 32,
            stride: 32,
            ..shape(128)
        },
    ] {
        let projected = |t, key| {
            let a = s.angles(t);
            let mut x = vec![0.; s.d];
            x[0] = a[0].1;
            x[s.stride] = a[0].0;
            s.project(&x, if key { Some(&[0.; 128]) } else { None }, 0, &a, None)
        };
        let dot = |t| {
            projected(t, true)
                .iter()
                .zip(projected(t + 7, false))
                .map(|(x, y)| x * y)
                .sum::<f32>()
        };
        assert!((dot(0) - dot(1000)).abs() < 1e-5);
        assert!((dot(0) - 7f32.cos() * (s.pairs as f32 / 16.).sqrt()).abs() < 1e-5);
    }
}

#[test]
fn fp32_value_sum_is_four_kib_at_width_1024() {
    let mut l = layer(
        Shape {
            nq: 16,
            nk: 8,
            ..shape(128)
        },
        1024,
    );
    l.append(0, &[0.; 2048], &[0.5; 2048]).unwrap();
    assert_eq!(size_of_val(l.sum.as_slice()), 4096);
    assert_eq!(l.sum, [1.; 1024]);
    assert!(l.append(1, &[0.; 1024], &[0.; 1024]).is_err());
}

#[test]
fn randomized_gqa_dense_parity_against_independent_fp64() {
    let s = Shape {
        nq: 6,
        nk: 2,
        ..shape(32)
    };
    let n = 193;
    let mut seed = 42u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 24) as f32 - 128.) / 64.
    };
    let mut tensor = |len| (0..len).map(|_| random()).collect::<Vec<_>>();
    let q = tensor(s.nq * s.d);
    let k = tensor(n * s.nk * s.d);
    let v = tensor(n * s.nk * s.d);
    let mut layer = layer(s, 336);
    layer.append(0, &k, &v).unwrap();
    let mut got = vec![0.; q.len()];
    layer.attend(&q, &mut got).unwrap();
    let mut max_err = 0f64;
    for g in 0..s.nq {
        let start = g / (s.nq / s.nk) * s.d;
        let head = |x: &[f32]| {
            x.chunks_exact(s.d * s.nk)
                .flat_map(|row| row[start..start + s.d].iter().copied())
                .collect::<Vec<_>>()
        };
        let range = g * s.d..(g + 1) * s.d;
        let (want, _) = reference(&q[range.clone()], &head(&k), &head(&v), 0..n);
        let got: Vec<_> = got[range].iter().copied().map(f64::from).collect();
        max_err = max_err.max(error(&got, &want));
    }
    eprintln!("DemandKV randomized GQA vs FP64 max abs={max_err:.9}");
    assert!(max_err < 2e-6);
}

#[test]
fn staged_multihead_suffix_matches_sparse_decode_and_reuses_buffer() {
    let gpu = crate::linear::Linear::new().unwrap();
    let mut stage = Stage::default();
    let s = Shape {
        nq: 4,
        nk: 2,
        pairs: 4,
        ..shape(16)
    };
    let mut staged = layer(s, 336);
    let mut direct = layer(s, 336);
    let width = s.nk * s.d;
    let n = 401;
    let signal = |i: usize| ((i * 17 % 97) as f32 - 48.) / 32.;
    let keys: Vec<_> = (0..n * width).map(signal).collect();
    let values: Vec<_> = (0..n * width).map(|i| signal(i * 7)).collect();
    direct.append(0, &keys, &values).unwrap();
    for span in [0..129, 129..n] {
        let view = stage
            .prepare(&gpu, &staged, span.start, span.len())
            .unwrap();
        // Exercise the same token-major layout a completed GQA command exposes.
        let mut rows = Vec::new();
        for t in 0..span.end {
            let r = t * width..(t + 1) * width;
            rows.extend(
                keys[r.clone()]
                    .iter()
                    .chain(&values[r])
                    .copied()
                    .map(f16::from_f32),
            );
        }
        stage.write_test_suffix(span.start * 2 * width, &rows);
        stage.commit(&mut staged, span.end).unwrap();
        let other = layer(s, 336);
        assert_eq!(
            view.buffer,
            stage.prepare(&gpu, &other, 0, span.end).unwrap().buffer
        );
    }
    assert_eq!(staged.sum, direct.sum);
    assert_eq!(staged.cold.rows(), direct.cold.rows());
    let q: Vec<_> = (0..s.nq * s.d).map(signal).collect();
    assert_eq!(
        staged.select(&q, 84).unwrap().pages,
        direct.select(&q, 84).unwrap().pages
    );
    let mut a = vec![0.; q.len()];
    let mut b = a.clone();
    staged.attend(&q, &mut a).unwrap();
    direct.attend(&q, &mut b).unwrap();
    assert_eq!(a, b);
}

#[test]
fn fp64_static_checkpoint_scores_all_projections_and_skips_query_gates() {
    use serde_json::json;
    use std::fs;
    let dir = std::env::temp_dir().join(format!("inferrax-spectral-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut header = json!({});
    let mut bytes = Vec::new();
    let names = ["wide", "bottleneck"].map(String::from);
    for base in &names {
        for (i, p) in ["q", "k", "v", "o"].iter().enumerate() {
            let start = bytes.len();
            let scale = (i + 1) as f32;
            let mut rows = Vec::new();
            for r in 0..4 {
                for col in 0..4 {
                    let nz = if base == "wide" { r == col } else { col == 0 };
                    rows.push(if nz { scale } else { 0. });
                }
                if *p == "q" && r % 2 == 1 {
                    rows.extend([if base == "wide" { 0. } else { 1e3 }; 8]);
                }
            }
            bytes.extend(rows.iter().flat_map(|x| x.to_le_bytes()));
            header[format!("{base}.{p}_proj.weight")] = json!({
                "shape":[rows.len()/4,4],"dtype":"F32","data_offsets":[start,bytes.len()]
            });
        }
    }
    let mut header = header.to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        dir.join("model.safetensors"),
        [header.len().to_le_bytes().to_vec(), header, bytes].concat(),
    )
    .unwrap();
    fs::write(dir.join("config.json"), "{}").unwrap();
    // SAFETY: this test owns the immutable fixture until the mapping is dropped.
    let c = unsafe { Checkpoint::open(&dir) }.unwrap();
    let scores = names
        .each_ref()
        .map(|name| budget::score(&c, name, 2).unwrap());
    // Each projection has energy 4*scale^2 and participation ratio 4 or 1.
    assert_eq!(scores, [40., 20.]);
    let plan = Plan {
        config: Default::default(),
        weights: Vec::new(),
        allocation: Default::default(),
    };
    let layers = plan
        .load(
            &c,
            Shape {
                nq: 2,
                nk: 2,
                ..shape(2)
            },
            &names,
            Rc::new(Cell::new(0)),
        )
        .unwrap();
    let q = layers.first().unwrap().quotas.borrow();
    assert!(q.profile.is_none());
    assert!(q.base.first() > q.base.last());
    assert_eq!(
        q.base.iter().sum::<usize>() * PAGE,
        plan.config.budget * names.len()
    );
    drop(c);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn metal_gather_matches_cpu_for_partial_pages_and_gqa() {
    let gpu = crate::linear::Linear::new().unwrap();
    for (d, budget) in [(4, 320), (128, 336), (256, 320), (256, 1024)] {
        let s = Shape {
            nq: 6,
            nk: 2,
            ..shape(d)
        };
        let mut l = layer(s, budget);
        let seq = |count, phase| {
            (0..count)
                .map(|j| ((j * 73 + phase) as f32 * 0.003).sin())
                .collect::<Vec<_>>()
        };
        let q = seq(s.nq * d, 0usize);
        let width = s.nk * d;
        l.append(0, &seq(width * 511, 1), &seq(width * 511, 7))
            .unwrap();
        for n in 511..515 {
            if n > 511 {
                l.append(n - 1, &seq(width, n), &seq(width, n + 1)).unwrap();
            }
            let mut cpu = vec![0.; q.len()];
            let mut metal = vec![0.; q.len()];
            l.attend(&q, &mut cpu).unwrap();
            l.decode_host(&gpu, &q, &mut metal).unwrap();
            assert!(l.decode.view.is_some());
            for (a, b) in cpu.iter().zip(&metal) {
                assert!((a - b).abs() < 1e-5, "d={d} n={n}: {a} vs {b}");
            }
        }
    }
}
