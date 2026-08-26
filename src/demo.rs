//! In-process synthetic demo used by the Slint app and the C ABI.

use crate::encode::{fingerprint32, ConcatGenome};
use crate::index::CompactIndex;
use crate::io::FastqRead;
use crate::{backend_name, Mapper, DEFAULT_K, DEFAULT_MAX_HAM, DEFAULT_MAX_OCC, DEFAULT_S};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct DemoResult {
    pub backend: String,
    pub n: usize,
    pub mapped: usize,
    pub correct: usize,
    pub map_ms: f64,
    pub index_ms: f64,
    pub ram_mb: f64,
    pub unique: usize,
}

impl DemoResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"backend\":\"{}\",\"n\":{},\"mapped\":{},\"correct\":{},\"map_ms\":{:.2},\"index_ms\":{:.2},\"ram_mb\":{:.3},\"unique\":{}}}",
            self.backend,
            self.n,
            self.mapped,
            self.correct,
            self.map_ms,
            self.index_ms,
            self.ram_mb,
            self.unique
        )
    }
}

pub fn selftest() -> bool {
    let samples = [0u64, 1, 2, 123456789, (1u64 << 40) + 99];
    let expect = [0u32, 1126469479, 2252938959, 2107965528, 3910297067];
    samples.into_iter().zip(expect).all(|(x, e)| fingerprint32(x) == e)
}

pub fn run_synthetic() -> Result<DemoResult, String> {
    let mut rng: u64 = 0xC0FFEE_u64.wrapping_mul(0x9E3779B97F4A7C15);
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let glen = 48_000usize;
    let mut seq = vec![0u8; glen];
    for b in &mut seq {
        *b = (next() % 4) as u8;
    }
    let genome = ConcatGenome::from_seq("demo", seq);
    let nreads = 240usize;
    let len = 75usize;
    let mut reads = Vec::with_capacity(nreads);
    let mut truth = Vec::with_capacity(nreads);
    for i in 0..nreads {
        let pos = (next() as usize) % (glen - len);
        let mut r = genome.seq[pos..pos + len].to_vec();
        if i % 5 == 0 {
            r[len / 2] = (r[len / 2] + 1) % 4;
        }
        reads.push(FastqRead {
            name: format!("q{i:04}"),
            seq: r,
        });
        truth.push(pos as i32);
    }
    let t0 = Instant::now();
    let idx = CompactIndex::build(genome, DEFAULT_K, DEFAULT_S, DEFAULT_MAX_OCC);
    let index_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ram_mb = idx.ram_bytes() as f64 / 1e6;
    let unique = idx.unique_keys.len();
    let t1 = Instant::now();
    let mut mapper = Mapper::from_index(idx)?;
    let (start, ..) = mapper.map_reads(&reads, DEFAULT_MAX_HAM, 1024)?;
    let map_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let mapped = start.iter().filter(|s| **s >= 0).count();
    let correct = start
        .iter()
        .zip(truth.iter())
        .filter(|(s, t)| **s >= 0 && (**s - **t).abs() <= 10)
        .count();
    Ok(DemoResult {
        backend: backend_name().to_string(),
        n: nreads,
        mapped,
        correct,
        map_ms,
        index_ms,
        ram_mb,
        unique,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_selftest() {
        assert!(selftest());
    }

    #[test]
    fn synthetic_maps_all() {
        let r = run_synthetic().expect("synthetic demo");
        assert_eq!(r.n, 240);
        assert_eq!(r.mapped, 240);
        assert_eq!(r.correct, 240);
    }
}
