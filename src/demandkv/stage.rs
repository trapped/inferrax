//! Borrow a single shared Metal buffer for one global attention submission.
//! Metal stores [token][K or V][head][channel]. Cold storage groups K and V
//! by head. Only the newly written suffix is indexed after the GPU wait.
use super::Layer;
use crate::{
    linear::{Linear, attention::KvView},
    ops::OpsBuffer,
};
use half::f16;

#[derive(Default)]
pub(crate) struct Stage(Option<OpsBuffer>);

impl Stage {
    pub fn prepare(
        &mut self,
        gpu: &Linear,
        layer: &Layer,
        pos: usize,
        n: usize,
    ) -> Result<KvView, String> {
        if pos != layer.len || n == 0 {
            return Err(format!("invalid DemandKV prefill position {pos}"));
        }
        let d = layer.shape.d;
        let width = d * layer.shape.nk;
        let bytes = (pos + n)
            .checked_mul(width * 4)
            .ok_or("DemandKV staging overflow")?;
        if self.0.as_ref().is_none_or(|b| b.bytes() < bytes) {
            self.0 = None; // Release the previous slab before growing.
            self.0 = Some(OpsBuffer::new(gpu, bytes, true)?);
        }
        let buf = self.0.as_mut().unwrap();
        let prefix = buf.as_mut_slice::<f16>(2 * pos * width);
        for (src, dst) in layer
            .cold
            .rows()
            .chunks_exact(2 * width)
            .zip(prefix.chunks_exact_mut(2 * width))
        {
            for (h, pair) in src.chunks_exact(2 * d).enumerate() {
                dst[h * d..][..d].copy_from_slice(&pair[..d]);
                dst[width + h * d..][..d].copy_from_slice(&pair[d..]);
            }
        }
        Ok(KvView {
            buffer: buf.raw(),
            offset: 0,
            bytes,
        })
    }

    pub fn commit(&self, layer: &mut Layer, end: usize) -> Result<(), String> {
        let width = layer.shape.nk * layer.shape.d;
        let rows = self.0.as_ref().unwrap().as_slice::<f16>(end * 2 * width);
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for tile in rows[layer.len * 2 * width..].chunks(128 * 2 * width) {
            keys.clear();
            values.clear();
            for row in tile.chunks_exact(2 * width) {
                keys.extend(row[..width].iter().map(|x| x.to_f32()));
                values.extend(row[width..].iter().map(|x| x.to_f32()));
            }
            layer.append(layer.len, &keys, &values)?;
        }
        Ok(())
    }
}

#[cfg(test)]
impl Stage {
    pub fn write_test_suffix(&mut self, start: usize, rows: &[f16]) {
        let data = self.0.as_mut().unwrap().as_mut_slice(rows.len());
        assert_eq!(data[..start], rows[..start]);
        data[start..].copy_from_slice(&rows[start..]);
    }
}
