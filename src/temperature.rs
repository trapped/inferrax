use crate::Checkpoint;
use serde_json::Value;

/// Multiplier of global QK logits, with an optional long-context correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionTemperature {
    pub gain: f32,
    pub auto: bool,
}

impl Default for AttentionTemperature {
    fn default() -> Self {
        Self {
            gain: 1.,
            auto: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct NativeTemperature {
    gain: f32,
    automatic: u32,
}

impl From<AttentionTemperature> for NativeTemperature {
    fn from(t: AttentionTemperature) -> Self {
        Self {
            gain: t.gain,
            automatic: u32::from(t.auto),
        }
    }
}

impl Default for NativeTemperature {
    fn default() -> Self {
        AttentionTemperature::default().into()
    }
}

impl AttentionTemperature {
    pub(crate) fn validate(self) -> Result<(), String> {
        if self.gain.is_finite() && self.gain > 0. {
            Ok(())
        } else {
            Err("--attn-temp-gain requires a finite positive multiplier".into())
        }
    }

    pub(crate) fn resolve(mut self, cfg: &Value, layer: &str) -> Self {
        if !self.auto {
            return self;
        }
        // Missing RoPE type means default. Respect existing scaling in either
        // metadata format, including per-attention-kind configurations.
        for rope in [cfg, &cfg["rope_parameters"], &cfg["rope_scaling"]] {
            let specific = rope.get(layer).unwrap_or(&rope["full_attention"]);
            for v in [rope, specific] {
                let kind = v.get("rope_type").or_else(|| v.get("type"));
                if kind.is_some_and(|k| !k.is_null() && k != "default")
                    || ["attention_factor", "mscale", "mscale_all_dim"]
                        .iter()
                        .any(|k| v[*k].as_f64().is_some_and(|x| x != 1.))
                    || ["log_scaling_floor", "log_scaling_n_floor"]
                        .iter()
                        .any(|k| v[*k].as_f64().is_some_and(|x| x > 0.))
                {
                    self.auto = false;
                }
            }
        }
        self
    }

    // Mirror attention_gain in Metal. Absolute zero-based positions keep
    // chunking, warm prefix extensions and one-token decode consistent.
    pub(crate) fn at(self, pos: usize) -> f32 {
        if self.auto && pos > 16384 {
            self.gain * ((pos as f32).log2() / 14.)
        } else {
            self.gain
        }
    }

    pub(crate) fn scale(self, pos: usize, query: &mut [f32]) {
        let gain = self.at(pos);
        if gain != 1. {
            for x in query {
                *x *= gain;
            }
        }
    }
}

impl Checkpoint {
    pub(crate) fn global_temperature(&self) -> AttentionTemperature {
        self.temperature.resolve(self.text(), "full_attention")
    }

    pub(crate) fn layer_temperature(&self, cfg: &Value, index: usize) -> AttentionTemperature {
        let kind = cfg["layer_types"][index]
            .as_str()
            .unwrap_or("full_attention");
        self.temperature.resolve(cfg, kind)
    }

    pub fn set_attention_temperature(&mut self, temp: AttentionTemperature) -> Result<(), String> {
        temp.validate()?;
        if self.temperature != temp {
            self.temperature = temp;
            self.clear_attention_template();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fp64_absolute_position_gain_and_rope_guards() {
        let auto = AttentionTemperature {
            auto: true,
            ..Default::default()
        };
        let default = auto.resolve(
            &json!({"rope_parameters":{"full_attention":{"rope_type":"default"}}}),
            "full_attention",
        );
        let mixed = json!({"rope_parameters":{"indexed_attention":{"rope_type":"yarn"}, "full_attention":{"rope_type":"default"}}});
        assert!(auto.resolve(&mixed, "full_attention").auto);
        assert!(!auto.resolve(&mixed, "indexed_attention").auto);
        for pos in 0..=16384 {
            assert_eq!(default.at(pos).to_bits(), 1f32.to_bits());
        }
        let mut worst = 0f64;
        for pos in [16385, 20001, 32768, 65535, 1000000] {
            let expected = (pos as f64).ln() / 16384f64.ln();
            worst = worst.max((default.at(pos) as f64 - expected).abs());
            assert!(default.at(pos) > 1.);
            assert_eq!(AttentionTemperature::default().at(pos), 1.);
        }
        eprintln!("FP64 temperature max abs={worst:e}");
        assert!(worst < 2e-7);
        for cfg in [
            json!({"rope_scaling":{"type":"yarn"}}),
            json!({"rope_parameters":{"full_attention":{"rope_type":"proportional"}}}),
            json!({"rope_parameters":{"attention_factor":1.2}}),
        ] {
            assert_eq!(auto.resolve(&cfg, "full_attention").at(65536), 1.);
            assert_eq!(
                AttentionTemperature { gain: 1.5, ..auto }
                    .resolve(&cfg, "full_attention")
                    .at(65536),
                1.5
            );
        }
    }
}
