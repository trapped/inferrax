//! Append-only FP16 master. A file-backed master has no persistent pathname.
//! Use write_all to report disk-full errors before exposing new rows.
use super::{PAGE, RECENT, SINK};
use half::f16;
use memmap2::Mmap;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) enum Cold {
    Host { map: memmap2::MmapMut, used: usize },
    Disk { file: File, map: Mmap, used: usize },
}

impl Cold {
    pub fn new(dir: Option<&Path>) -> Result<Self, String> {
        let Some(dir) = dir else {
            // Dedicated page-aligned storage for Metal bytesNoCopy views.
            let map = memmap2::MmapMut::map_anon(65536).map_err(|e| e.to_string())?;
            return Ok(Self::Host { map, used: 0 });
        };
        static ID: AtomicU64 = AtomicU64::new(0);
        let path = dir.join(format!(
            "inferrax-kv-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let init = || -> std::io::Result<_> {
            fs::create_dir_all(dir)?;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)?;
            fs::remove_file(&path)?;
            file.set_len(65536)?;
            // SAFETY: private unlinked file, never truncated. Only appended
            // outside the initialized range, with exclusive access to self.
            let map = unsafe { Mmap::map(&file)? };
            Ok(Self::Disk { file, map, used: 0 })
        };
        init().map_err(|e| format!("--demandkv-cold-dir {}: {e}", dir.display()))
    }
    pub fn append(&mut self, data: &[f16]) -> std::io::Result<()> {
        match self {
            Self::Host { map, used } => {
                let end = *used + size_of_val(data);
                if end > map.len() {
                    let mut next = memmap2::MmapMut::map_anon(end.next_power_of_two())?;
                    next[..*used].copy_from_slice(&map[..*used]);
                    *map = next;
                }
                // SAFETY: f16 has no padding and the length is in bytes.
                map[*used..end].copy_from_slice(unsafe { data.align_to::<u8>() }.1);
                *used = end;
            }
            Self::Disk { file, map, used } => {
                let end = *used + size_of_val(data);
                if end > map.len() {
                    file.set_len(end.next_power_of_two() as u64)?;
                    // SAFETY: same ownership as in new, file only grows.
                    *map = unsafe { Mmap::map(&*file)? };
                }
                // SAFETY: f16 has no padding; view only for this write.
                file.write_all(unsafe { data.align_to::<u8>() }.1)?;
                *used = end;
            }
        }
        Ok(())
    }
    pub fn rows(&self) -> &[f16] {
        match self {
            // SAFETY: anonymous mappings are aligned, and append writes whole f16 values.
            Self::Host { map, used } => unsafe { map[..*used].align_to::<f16>() }.1,
            // SAFETY: page-aligned mapping, whole f16 elements written by
            // append. All bit patterns are valid, no writers while borrowed.
            Self::Disk { map, used, .. } => unsafe { map[..*used].align_to::<f16>() }.1,
        }
    }
}

struct Slot {
    id: usize,
    referenced: bool,
    data: Vec<f16>,
}

pub(super) struct Clock {
    capacity: usize,
    hand: usize,
    table: HashMap<usize, usize>,
    slots: Vec<Slot>,
}
impl Clock {
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            hand: 0,
            table: HashMap::new(),
            slots: Vec::new(),
        }
    }
    // Per head. Partial final pages can grow, but initialized rows never change.
    pub fn get(&mut self, id: usize, master: &[f16], head: usize, nk: usize, d: usize) -> &[f16] {
        let width = 2 * d;
        let row = width * nk;
        let start = id * PAGE * row;
        let len = ((master.len() - start) / row).min(PAGE) * width;
        let i = if let Some(&i) = self.table.get(&id) {
            i
        } else {
            let i = if self.slots.len() < self.capacity {
                self.slots.push(Slot {
                    id,
                    referenced: false,
                    data: Vec::with_capacity(width * PAGE),
                });
                self.slots.len() - 1
            } else {
                loop {
                    let i = self.hand;
                    self.hand = (i + 1) % self.capacity;
                    let s = &mut self.slots[i];
                    // Pin the sinks and the moving recent window. Keep a
                    // victim available even with a sub-window capacity.
                    let recent = (master.len() / row).saturating_sub(RECENT) / PAGE;
                    if self.capacity > (SINK + RECENT) / PAGE + 1
                        && (s.id < SINK / PAGE || s.id >= recent)
                    {
                        continue;
                    }
                    if s.referenced {
                        s.referenced = false;
                        continue;
                    }
                    self.table.remove(&s.id);
                    s.data.clear();
                    s.id = id;
                    break i;
                }
            };
            self.table.insert(id, i);
            i
        };
        let slot = &mut self.slots[i];
        slot.referenced = true;
        while slot.data.len() < len {
            let at = start + slot.data.len() / width * row + head * width;
            slot.data.extend_from_slice(&master[at..at + width]);
        }
        &slot.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_second_chance_partial_growth_and_lossless_mmap_reload() {
        let dir =
            std::env::temp_dir().join(format!("inferrax-demandkv-store-{}", std::process::id()));
        for path in [None, Some(dir.as_path())] {
            let mut cold = Cold::new(path).unwrap();
            let raw: Vec<_> = (0..65536).map(|x| f16::from_bits(x as u16)).collect();
            cold.append(&raw[..4]).unwrap();
            let mut cache = Clock::new(3);
            assert_eq!(cache.get(0, cold.rows(), 0, 1, 2).len(), 4);
            cold.append(&raw[4..]).unwrap();
            for id in [0, 1, 2, 3, 1, 4] {
                let bits: Vec<_> = cache
                    .get(id, cold.rows(), 0, 1, 2)
                    .iter()
                    .map(|x| x.to_bits() as usize)
                    .collect();
                assert_eq!(bits, (id * 16..id * 16 + 16).collect::<Vec<_>>());
            }
            assert!(cache.table.contains_key(&1));
            assert!(!cache.table.contains_key(&0) && !cache.table.contains_key(&2));
            assert_eq!(cache.get(0, cold.rows(), 0, 1, 2), &raw[..16]);
            for id in (0..4096).rev() {
                let got = cache.get(id, cold.rows(), 0, 1, 2);
                assert!(
                    got.iter()
                        .zip(&raw[id * 16..])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            assert_eq!(cache.slots.len(), 3);
        }
        fs::remove_dir(dir).unwrap();
    }
}
