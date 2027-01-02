//! Weight-Space Programming (WSP) low-rank adapter loader (`.safetensors`).
//!
//! Supports closed-form rank-1/low-rank steering adapters such as
//! `Inkling-2-Mini-Thinkingless` (`thinkingless_lora.safetensors` and its
//! norm-matched orthogonal control `thinkingless_control.safetensors`).

use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct WspLayerAdapter {
    pub layer: usize,
    pub module: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[rank, in_dim]`.
    pub a: Vec<f32>,
    /// Row-major `[out_dim, rank]`.
    pub b: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct WspAdapter {
    pub path: PathBuf,
    pub scale: f32,
    pub layers: Vec<WspLayerAdapter>,
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) & 1) as u32;
    let e = ((bits >> 10) & 0x1F) as u32;
    let m = (bits & 0x3FF) as u32;
    let out = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee: i32 = -14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x3FF;
            (s << 31) | (((ee + 127) as u32) << 23) | (mm << 13)
        }
    } else if e == 0x1F {
        (s << 31) | 0x7F80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!("wsp: F32 byte length {} not divisible by 4", raw.len()));
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "F16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!("wsp: F16 byte length {} not divisible by 2", raw.len()));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!("wsp: BF16 byte length {} not divisible by 2", raw.len()));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => Err(format!("wsp: unsupported safetensors dtype {other}")),
    }
}

fn parse_layer_and_module(stem: &str) -> Option<(usize, String)> {
    let parts: Vec<&str> = stem.split('.').collect();
    let idx = parts.iter().position(|&p| p == "layers")?;
    let layer = parts.get(idx + 1)?.parse::<usize>().ok()?;
    let module = parts[idx + 2..].join(".");
    if module.is_empty() {
        return None;
    }
    Some((layer, module))
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

impl WspAdapter {
    pub fn load(path: &Path, scale: f32) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("wsp: failed to read {}: {e}", path.display()))?;
        if bytes.len() < 8 {
            return Err(format!("wsp: truncated safetensors header in {}", path.display()));
        }
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if 8 + hlen > bytes.len() {
            return Err(format!("wsp: invalid header length {hlen} in {}", path.display()));
        }
        let hdr: Value = serde_json::from_slice(&bytes[8..8 + hlen])
            .map_err(|e| format!("wsp: invalid header JSON in {}: {e}", path.display()))?;
        let obj = hdr.as_object().ok_or("wsp: safetensors header is not an object")?;
        let base = 8 + hlen;

        let mut a_map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut b_map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();

        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let (stem, is_a) = if let Some(s) = name.strip_suffix(".lora_A.weight") {
                (s, true)
            } else if let Some(s) = name.strip_suffix(".lora_B.weight") {
                (s, false)
            } else {
                continue;
            };
            let dtype = meta["dtype"]
                .as_str()
                .ok_or_else(|| format!("wsp: missing dtype for {name}"))?;
            let shape: Vec<usize> = meta["shape"]
                .as_array()
                .ok_or_else(|| format!("wsp: missing shape for {name}"))?
                .iter()
                .map(|v| v.as_u64().ok_or_else(|| format!("wsp: bad dim for {name}")).map(|n| n as usize))
                .collect::<Result<_, _>>()?;
            if shape.len() != 2 {
                continue;
            }
            let offs = meta["data_offsets"]
                .as_array()
                .ok_or_else(|| format!("wsp: missing data_offsets for {name}"))?;
            let o0 = offs.first().and_then(Value::as_u64).ok_or("wsp: bad offset 0")? as usize;
            let o1 = offs.get(1).and_then(Value::as_u64).ok_or("wsp: bad offset 1")? as usize;
            if base + o1 > bytes.len() || o0 > o1 {
                return Err(format!("wsp: out-of-bounds offsets [{o0}, {o1}] for {name}"));
            }
            let vals = decode_f32(&bytes[base + o0..base + o1], dtype)?;
            let expect = shape[0] * shape[1];
            if vals.len() != expect {
                return Err(format!("wsp: {name} len {} != shape product {expect}", vals.len()));
            }
            if is_a {
                a_map.insert(stem.to_owned(), (shape, vals));
            } else {
                b_map.insert(stem.to_owned(), (shape, vals));
            }
        }

        let mut layers = Vec::new();
        let mut keys: Vec<String> = a_map.keys().cloned().collect();
        keys.sort();
        for stem in keys {
            let Some((b_shape, b_raw)) = b_map.remove(&stem) else {
                continue;
            };
            let (a_shape, a_raw) = a_map.remove(&stem).unwrap();
            let (rank, in_dim) = (a_shape[0], a_shape[1]);
            let (out_dim, b_rank) = (b_shape[0], b_shape[1]);
            if rank != b_rank {
                return Err(format!("wsp: rank mismatch for {stem}: A={rank} B={b_rank}"));
            }
            let Some((layer, module)) = parse_layer_and_module(&stem) else {
                continue;
            };
            // Skip zero pairs and compact out zero-norm rank components.
            let mut active = Vec::new();
            for r in 0..rank {
                let a_row = &a_raw[r * in_dim..(r + 1) * in_dim];
                let a_norm = l2_norm(a_row);
                if a_norm < 1e-12 {
                    continue;
                }
                let mut b_sq = 0.0f32;
                for o in 0..out_dim {
                    let v = b_raw[o * rank + r];
                    b_sq += v * v;
                }
                if b_sq.sqrt() < 1e-12 {
                    continue;
                }
                active.push(r);
            }
            if active.is_empty() {
                continue;
            }
            let eff_rank = active.len();
            if eff_rank > 32 {
                return Err(format!("wsp: effective rank {eff_rank} > 32 unsupported for {stem}"));
            }
            let mut a = Vec::with_capacity(eff_rank * in_dim);
            for &r in &active {
                a.extend_from_slice(&a_raw[r * in_dim..(r + 1) * in_dim]);
            }
            let mut b = Vec::with_capacity(out_dim * eff_rank);
            for o in 0..out_dim {
                for &r in &active {
                    b.push(b_raw[o * rank + r]);
                }
            }
            layers.push(WspLayerAdapter {
                layer,
                module,
                rank: eff_rank,
                in_dim,
                out_dim,
                a,
                b,
            });
        }
        layers.sort_by_key(|l| (l.layer, l.module.clone()));
        Ok(Self {
            path: path.to_path_buf(),
            scale,
            layers,
        })
    }

    pub fn for_layer(&self, layer: usize, modules: &[&str]) -> Option<&WspLayerAdapter> {
        self.layers
            .iter()
            .find(|l| l.layer == layer && modules.contains(&l.module.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = serde_json::Map::new();
        let mut body = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let o0 = body.len();
            body.extend_from_slice(raw);
            let o1 = body.len();
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".into(), Value::String(dtype.into()));
            entry.insert(
                "shape".into(),
                Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect()),
            );
            entry.insert(
                "data_offsets".into(),
                Value::Array(vec![Value::from(o0 as u64), Value::from(o1 as u64)]),
            );
            hdr.insert(name.into(), Value::Object(entry));
        }
        let hbytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + body.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&body);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn wsp_synthetic_roundtrip_and_rank_compaction() {
        let dir = std::env::temp_dir().join(format!("wsp_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test_lora.safetensors");
        // rank=4 with only slot 2 active
        let mut a = [0.0f32; 4 * 8];
        for k in 0..8 {
            a[2 * 8 + k] = (k + 1) as f32 * 0.1;
        }
        let mut b = [0.0f32; 6 * 4];
        for o in 0..6 {
            b[o * 4 + 2] = (o + 1) as f32 * 0.25;
        }
        let ab: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bb: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let zb: Vec<u8> = vec![0u8; 4 * 8 * 4];
        let zb2: Vec<u8> = vec![0u8; 6 * 4 * 4];
        write_test_safetensors(
            &path,
            &[
                ("language_model.layers.11.attn.wo_ud.lora_A.weight", "F32", &[4, 8], &ab),
                ("language_model.layers.11.attn.wo_ud.lora_B.weight", "F32", &[6, 4], &bb),
                ("language_model.layers.1.attn.wo_ud.lora_A.weight", "F32", &[4, 8], &zb),
                ("language_model.layers.1.attn.wo_ud.lora_B.weight", "F32", &[6, 4], &zb2),
            ],
        );
        let ad = WspAdapter::load(&path, 0.75).unwrap();
        assert_eq!(ad.layers.len(), 1);
        let l = &ad.layers[0];
        assert_eq!(l.layer, 11);
        assert_eq!(l.module, "attn.wo_ud");
        assert_eq!(l.rank, 1);
        assert_eq!(l.in_dim, 8);
        assert_eq!(l.out_dim, 6);
        assert!((l.a[0] - 0.1).abs() < 1e-6);
        assert!((l.b[5] - 1.5).abs() < 1e-6);
        assert!((ad.scale - 0.75).abs() < 1e-6);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wsp_loads_thinkingless_adapter_if_present() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p = PathBuf::from(home).join("models/Inkling-2-Mini-Thinkingless/adapters/thinkingless_lora.safetensors");
        if !p.exists() {
            return;
        }
        let ad = WspAdapter::load(&p, 1.0).unwrap();
        let ids: Vec<usize> = ad.layers.iter().map(|l| l.layer).collect();
        assert_eq!(ids, vec![0, 11, 12, 16, 17]);
        for l in &ad.layers {
            assert_eq!(l.module, "attn.wo_ud");
            assert_eq!(l.rank, 1);
            assert_eq!(l.in_dim, 3072);
            assert_eq!(l.out_dim, 2304);
        }
    }
}
