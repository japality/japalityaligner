use crate::encode::{fingerprint32, is_open_syncmer, pack_kmer, ConcatGenome, PAD};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

/// On-disk header (8 bytes). New files write `JALI2`; `TOPA2` from earlier builds still loads.
const MAGIC_WRITE: &[u8; 8] = b"JALI2\0\0\0";

fn magic_ok(mag: &[u8; 8]) -> bool {
    &mag[..5] == b"JALI2" || &mag[..5] == b"TOPA2"
}

#[derive(Clone)]
pub struct CompactIndex {
    pub genome: ConcatGenome,
    pub k: u32,
    pub s: u32,
    pub unique_keys: Vec<u32>,
    pub unique_pos: Vec<i32>,
    pub multi_keys: Vec<u32>,
    pub multi_off: Vec<i32>,
    pub multi_pos: Vec<i32>,
}

impl CompactIndex {
    pub fn build(genome: ConcatGenome, k: usize, s: usize, max_occ: usize) -> Self {
        let mut pairs: Vec<(u32, i32)> = Vec::new();
        let seq = &genome.seq;
        if seq.len() >= k {
            for i in 0..=seq.len() - k {
                let Some(km) = pack_kmer(seq, i, k) else {
                    continue;
                };
                if !is_open_syncmer(km, k, s) {
                    continue;
                }
                pairs.push((fingerprint32(km), i as i32));
            }
        }
        pairs.sort_unstable_by_key(|p| p.0);
        let mut unique_keys = Vec::new();
        let mut unique_pos = Vec::new();
        let mut multi_keys = Vec::new();
        let mut multi_off = vec![0i32];
        let mut multi_pos = Vec::new();
        let mut i = 0;
        while i < pairs.len() {
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == pairs[i].0 {
                j += 1;
            }
            let occ = j - i;
            if occ == 1 {
                unique_keys.push(pairs[i].0);
                unique_pos.push(pairs[i].1);
            } else if occ <= max_occ {
                multi_keys.push(pairs[i].0);
                for p in &pairs[i..j] {
                    multi_pos.push(p.1);
                }
                multi_off.push(multi_pos.len() as i32);
            }
            i = j;
        }
        Self {
            genome,
            k: k as u32,
            s: s as u32,
            unique_keys,
            unique_pos,
            multi_keys,
            multi_off,
            multi_pos,
        }
    }

    pub fn ram_bytes(&self) -> usize {
        let packed = (self.genome.seq.len() + 3) / 4;
        packed
            + self.unique_keys.len() * 4
            + self.unique_pos.len() * 4
            + self.multi_keys.len() * 4
            + self.multi_off.len() * 4
            + self.multi_pos.len() * 4
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(MAGIC_WRITE)?;
        f.write_all(&self.k.to_le_bytes())?;
        f.write_all(&self.s.to_le_bytes())?;
        f.write_all(&(self.genome.names.len() as u32).to_le_bytes())?;
        f.write_all(&(self.genome.seq.len() as u64).to_le_bytes())?;
        f.write_all(&(self.unique_keys.len() as u64).to_le_bytes())?;
        f.write_all(&(self.multi_keys.len() as u64).to_le_bytes())?;
        f.write_all(&(self.multi_pos.len() as u64).to_le_bytes())?;
        for n in &self.genome.names {
            let b = n.as_bytes();
            f.write_all(&(b.len() as u16).to_le_bytes())?;
            f.write_all(b)?;
        }
        for x in &self.genome.offsets {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &self.genome.chrom_len {
            f.write_all(&x.to_le_bytes())?;
        }
        f.write_all(&self.genome.seq)?;
        for x in &self.unique_keys {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &self.unique_pos {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &self.multi_keys {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &self.multi_off {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &self.multi_pos {
            f.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut f = File::open(path)?;
        let mut mag = [0u8; 8];
        f.read_exact(&mut mag)?;
        if !magic_ok(&mag) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let mut u32b = [0u8; 4];
        f.read_exact(&mut u32b)?;
        let k = u32::from_le_bytes(u32b);
        f.read_exact(&mut u32b)?;
        let s = u32::from_le_bytes(u32b);
        f.read_exact(&mut u32b)?;
        let nchrom = u32::from_le_bytes(u32b) as usize;
        let mut u64b = [0u8; 8];
        f.read_exact(&mut u64b)?;
        let glen = u64::from_le_bytes(u64b) as usize;
        f.read_exact(&mut u64b)?;
        let nuniq = u64::from_le_bytes(u64b) as usize;
        f.read_exact(&mut u64b)?;
        let nmk = u64::from_le_bytes(u64b) as usize;
        f.read_exact(&mut u64b)?;
        let nmp = u64::from_le_bytes(u64b) as usize;
        let mut names = Vec::with_capacity(nchrom);
        for _ in 0..nchrom {
            let mut lb = [0u8; 2];
            f.read_exact(&mut lb)?;
            let ln = u16::from_le_bytes(lb) as usize;
            let mut buf = vec![0u8; ln];
            f.read_exact(&mut buf)?;
            names.push(String::from_utf8_lossy(&buf).into_owned());
        }
        let mut offsets = vec![0i64; nchrom];
        let mut chrom_len = vec![0i64; nchrom];
        for x in offsets.iter_mut() {
            f.read_exact(&mut u64b)?;
            *x = i64::from_le_bytes(u64b);
        }
        for x in chrom_len.iter_mut() {
            f.read_exact(&mut u64b)?;
            *x = i64::from_le_bytes(u64b);
        }
        let mut seq = vec![0u8; glen];
        f.read_exact(&mut seq)?;
        let mut unique_keys = vec![0u32; nuniq];
        let mut unique_pos = vec![0i32; nuniq];
        for x in unique_keys.iter_mut() {
            f.read_exact(&mut u32b)?;
            *x = u32::from_le_bytes(u32b);
        }
        for x in unique_pos.iter_mut() {
            f.read_exact(&mut u32b)?;
            *x = i32::from_le_bytes(u32b);
        }
        let mut multi_keys = vec![0u32; nmk];
        let mut multi_off = vec![0i32; nmk + 1];
        let mut multi_pos = vec![0i32; nmp];
        for x in multi_keys.iter_mut() {
            f.read_exact(&mut u32b)?;
            *x = u32::from_le_bytes(u32b);
        }
        for x in multi_off.iter_mut() {
            f.read_exact(&mut u32b)?;
            *x = i32::from_le_bytes(u32b);
        }
        for x in multi_pos.iter_mut() {
            f.read_exact(&mut u32b)?;
            *x = i32::from_le_bytes(u32b);
        }
        Ok(Self {
            genome: ConcatGenome {
                names,
                seq,
                offsets,
                chrom_len,
            },
            k,
            s,
            unique_keys,
            unique_pos,
            multi_keys,
            multi_off,
            multi_pos,
        })
    }

    pub fn lookup_unique(&self, fp: u32) -> Option<i32> {
        match self.unique_keys.binary_search(&fp) {
            Ok(i) => Some(self.unique_pos[i]),
            Err(_) => None,
        }
    }

    pub fn lookup_multi(&self, fp: u32) -> &[i32] {
        match self.multi_keys.binary_search(&fp) {
            Ok(i) => {
                let a = self.multi_off[i] as usize;
                let b = self.multi_off[i + 1] as usize;
                &self.multi_pos[a..b]
            }
            Err(_) => &[],
        }
    }

    pub fn confirm(&self, gp: i32, km: u64) -> bool {
        let k = self.k as usize;
        if gp < 0 {
            return false;
        }
        pack_kmer(&self.genome.seq, gp as usize, k) == Some(km)
    }

    pub fn nearby_ham(&self, start: i32, read: &[u8]) -> (i32, i32) {
        let l = read.len();
        let g = self.genome.seq.len() as i32;
        let mut best_h = 99i32;
        let mut best_s = start;
        for d in -2i32..=2 {
            let s = start + d;
            if s < 0 || s + l as i32 > g {
                continue;
            }
            let mut h = 0i32;
            for i in 0..l {
                let a = self.genome.seq[s as usize + i];
                let b = read[i];
                if a != b || a > 3 || b > 3 {
                    h += 1;
                }
            }
            if h < best_h {
                best_h = h;
                best_s = s;
            }
        }
        (best_s, best_h)
    }

    pub fn cpu_rescue(&self, read: &[u8], max_ham: i32) -> Option<(i32, i32, i32)> {
        let rc: Vec<u8> = read
            .iter()
            .rev()
            .map(|&b| if b < 4 { 3 - b } else { 4 })
            .collect();
        for do_mm in [false, true] {
            let mut best: Option<(i32, i32, i32, i32)> = None;
            for (strand, seq) in [(0i32, read), (1i32, rc.as_slice())] {
                let (_u, _m, _mm, cluster) = self.debug_votes(seq, do_mm);
                let Some((st, nv)) = cluster else { continue };
                let (adj, h) = self.nearby_ham(st, seq);
                if self.genome.local_coord(adj).is_none() {
                    continue;
                }
                let h = if h <= max_ham {
                    h
                } else if let Some(ed) =
                    crate::align::verify_edit(&self.genome.seq, adj, read, strand, max_ham)
                {
                    ed
                } else {
                    continue;
                };
                if nv <= 0 {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, bh, bn, _)) => h < bh || (h == bh && nv > bn),
                };
                if better {
                    best = Some((adj, h, nv, strand));
                }
            }
            if let Some((s, h, _n, st)) = best {
                return Some((s, h, st));
            }
        }
        None
    }

    pub fn debug_votes(&self, read: &[u8], do_mm: bool) -> (usize, usize, usize, Option<(i32, i32)>) {
        let k = self.k as usize;
        let s = self.s as usize;
        let len = read.iter().rposition(|&b| b != PAD).map(|i| i + 1).unwrap_or(0);
        if len < k {
            return (0, 0, 0, None);
        }
        let mut votes = Vec::new();
        let mut n_u = 0usize;
        let mut n_m = 0usize;
        let mut n_mm = 0usize;
        let n = len - k + 1;
        for i in 0..n {
            let Some(km) = pack_kmer(read, i, k) else {
                continue;
            };
            let fp = fingerprint32(km);
            if let Some(gp) = self.lookup_unique(fp) {
                if self.confirm(gp, km) {
                    votes.push(gp - i as i32);
                    n_u += 1;
                }
            }
            if is_open_syncmer(km, k, s) {
                for &gp in self.lookup_multi(fp) {
                    if self.confirm(gp, km) {
                        votes.push(gp - i as i32);
                        n_m += 1;
                    }
                }
            }
            if do_mm && is_open_syncmer(km, k, s) {
                for j in 0..k {
                    let orig = ((km >> (2 * (k - 1 - j))) & 3) as u64;
                    for alt in 0..4u64 {
                        if alt == orig {
                            continue;
                        }
                        let sh = 2 * (k - 1 - j);
                        let nkm = (km & !(3u64 << sh)) | (alt << sh);
                        let nfp = fingerprint32(nkm);
                        if let Some(gp) = self.lookup_unique(nfp) {
                            if self.confirm(gp, nkm) {
                                votes.push(gp - i as i32);
                                n_mm += 1;
                            }
                        }
                    }
                }
            }
        }
        votes.sort_unstable();
        let mut best: Option<(i32, i32)> = None; // (start, count)
        let mut i = 0;
        while i < votes.len() {
            let mut j = i + 1;
            while j < votes.len() && votes[j] - votes[i] <= 2 {
                j += 1;
            }
            let c = (j - i) as i32;
            if best.map(|(_, bc)| c > bc).unwrap_or(true) {
                best = Some((votes[i], c));
            }
            i = j;
        }
        (n_u, n_m, n_mm, best)
    }
}
