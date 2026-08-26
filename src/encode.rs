//! DNA encoding matching the Python prototype (A=0 C=1 G=2 T=3 N=4).

pub const PAD: u8 = 4;
pub const CHROM_PAD: usize = 256;

#[inline]
pub fn encode_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[inline]
pub fn decode_base(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

pub fn encode_seq(raw: &[u8]) -> Vec<u8> {
    raw.iter().copied().filter(|c| *c != b'\n' && *c != b'\r').map(encode_base).collect()
}

pub fn decode_seq(seq: &[u8]) -> String {
    seq.iter().map(|&b| decode_base(b) as char).collect()
}

#[inline]
pub fn fingerprint32(x: u64) -> u32 {
    let mut h = x as i64;
    h ^= h >> 17;
    h = h.wrapping_mul(-7046029254386353131i64);
    h ^= h >> 31;
    h as u32
}

#[inline]
pub fn pack_kmer(seq: &[u8], pos: usize, k: usize) -> Option<u64> {
    if pos + k > seq.len() {
        return None;
    }
    let mut x = 0u64;
    for i in 0..k {
        let b = seq[pos + i];
        if b > 3 {
            return None;
        }
        x = (x << 2) | b as u64;
    }
    Some(x)
}

pub fn is_open_syncmer(kmer: u64, k: usize, s: usize) -> bool {
    let t = (k - s) / 2;
    let npos = k - s + 1;
    let mask = (1u64 << (2 * s)) - 1;
    let mut min_v = u64::MAX;
    let mut min_i = 0usize;
    for i in 0..npos {
        let shift = 2 * (k - s - i);
        let smer = (kmer >> shift) & mask;
        if smer < min_v {
            min_v = smer;
            min_i = i;
        }
    }
    min_i == t
}

#[derive(Clone)]
pub struct ConcatGenome {
    pub names: Vec<String>,
    pub seq: Vec<u8>,
    pub offsets: Vec<i64>,
    pub chrom_len: Vec<i64>,
}

impl ConcatGenome {
    pub fn from_seq(name: impl Into<String>, seq: Vec<u8>) -> Self {
        let chrom_len = seq.len() as i64;
        Self {
            names: vec![name.into()],
            seq,
            offsets: vec![0],
            chrom_len: vec![chrom_len],
        }
    }

    pub fn load_fasta(path: &str) -> std::io::Result<Self> {
        let raw = std::fs::read(path)?;
        let mut names = Vec::new();
        let mut seqs: Vec<Vec<u8>> = Vec::new();
        let mut cur: Vec<u8> = Vec::new();
        let mut name: Option<String> = None;
        for line in raw.split(|&c| c == b'\n') {
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                if let Some(n) = name.take() {
                    names.push(n);
                    seqs.push(std::mem::take(&mut cur));
                }
                let n = line[1..]
                    .split(|&c| c == b' ' || c == b'\t' || c == b'\r')
                    .next()
                    .unwrap_or(b"");
                name = Some(String::from_utf8_lossy(n).into_owned());
            } else {
                for &c in line {
                    if c != b'\r' {
                        cur.push(encode_base(c));
                    }
                }
            }
        }
        if let Some(n) = name {
            names.push(n);
            seqs.push(cur);
        }
        if seqs.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "empty FASTA"));
        }
        let mut offsets = Vec::new();
        let mut chrom_len = Vec::new();
        let mut seq = Vec::new();
        for (i, s) in seqs.into_iter().enumerate() {
            offsets.push(seq.len() as i64);
            chrom_len.push(s.len() as i64);
            seq.extend_from_slice(&s);
            if i + 1 != names.len() {
                seq.extend(std::iter::repeat(PAD).take(CHROM_PAD));
            }
        }
        Ok(Self {
            names,
            seq,
            offsets,
            chrom_len,
        })
    }

    pub fn local_coord(&self, pos: i32) -> Option<(usize, i32)> {
        let p = pos as i64;
        if p < 0 || p >= self.seq.len() as i64 {
            return None;
        }
        let mut cid = 0usize;
        for i in 0..self.offsets.len() {
            if self.offsets[i] <= p {
                cid = i;
            } else {
                break;
            }
        }
        let local = p - self.offsets[cid];
        if local < 0 || local >= self.chrom_len[cid] {
            return None;
        }
        Some((cid, local as i32))
    }
}
