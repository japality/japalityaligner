use std::env;
use std::path::Path;
use std::time::Instant;
use japality_aligner::encode::{fingerprint32, ConcatGenome};
#[cfg(feature = "cuda")]
use japality_aligner::gpu::fingerprint32_cuda_host;
use japality_aligner::index::CompactIndex;
use japality_aligner::io::load_fastq;
use japality_aligner::{map_fastq_to_sam, Mapper, DEFAULT_K, DEFAULT_MAX_HAM, DEFAULT_MAX_OCC, DEFAULT_S};

fn usage() {
    eprintln!(
        "japality-aligner
  index --ref <fa> --out <idx>
  map   --index <idx> --reads <fq> --out <sam> [--max-reads N] [--max-ham H]
  selftest
  bench --index <idx> --reads <fq> [--max-reads N]
  eval  --sam <sam> --truth <tsv>
  eval-seq --sam <sam> --truth <tsv> --index <idx>
  debug --index <idx> --reads <fq> --name <qname>"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(2);
    }
    match args[1].as_str() {
        "index" => cmd_index(&args[2..]),
        "map" => cmd_map(&args[2..]),
        "selftest" => cmd_selftest(),
        "bench" => cmd_bench(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "eval-seq" => cmd_eval_seq(&args[2..]),
        "debug" => cmd_debug(&args[2..]),
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].as_str())
}

fn cmd_index(args: &[String]) {
    let ref_fa = flag(args, "--ref").expect("--ref");
    let out = flag(args, "--out").expect("--out");
    let t0 = Instant::now();
    let g = ConcatGenome::load_fasta(ref_fa).expect("fasta");
    eprintln!(
        "loaded {} chroms, {} bp in {:.2}s",
        g.names.len(),
        g.seq.len(),
        t0.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    let idx = CompactIndex::build(g, DEFAULT_K, DEFAULT_S, DEFAULT_MAX_OCC);
    eprintln!(
        "index unique={} multi_keys={} multi_pos={} ram≈{:.1}MB in {:.2}s",
        idx.unique_keys.len(),
        idx.multi_keys.len(),
        idx.multi_pos.len(),
        idx.ram_bytes() as f64 / 1e6,
        t1.elapsed().as_secs_f64()
    );
    idx.save(Path::new(out)).expect("save");
    eprintln!("wrote {out}");
}

fn cmd_map(args: &[String]) {
    let idxp = flag(args, "--index").expect("--index");
    let fq = flag(args, "--reads").expect("--reads");
    let sam = flag(args, "--out").expect("--out");
    let max_reads = flag(args, "--max-reads").and_then(|s| s.parse().ok());
    let max_ham = flag(args, "--max-ham")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_HAM);
    let idx = CompactIndex::load(Path::new(idxp)).expect("load index");
    let (n, mapped, secs) = map_fastq_to_sam(idx, fq, sam, max_ham, max_reads).expect("map");
    eprintln!(
        "mapped {mapped}/{n} in {secs:.3}s  ({:.1} k reads/s)",
        n as f64 / secs / 1000.0
    );
}

fn cmd_bench(args: &[String]) {
    let idxp = flag(args, "--index").expect("--index");
    let fq = flag(args, "--reads").expect("--reads");
    let max_reads = flag(args, "--max-reads").and_then(|s| s.parse().ok());
    let idx = CompactIndex::load(Path::new(idxp)).expect("load index");
    let reads = load_fastq(fq, 0, max_reads).expect("fastq");
    let n = reads.len();
    let mut mapper = Mapper::from_index(idx).expect("gpu");
    // warmup
    let _ = mapper.map_reads(&reads[..n.min(2048)], DEFAULT_MAX_HAM, 2048);
    let t0 = Instant::now();
    let rescue = !args.iter().any(|a| a == "--no-rescue");
    let (start, ..) = mapper
        .map_reads_ex(&reads, DEFAULT_MAX_HAM, 65536, rescue)
        .expect("map");
    let secs = t0.elapsed().as_secs_f64();
    let mapped = start.iter().filter(|s| **s >= 0).count();
    println!(
        "n={n} mapped={mapped} frac={:.4} seconds={secs:.3} krps={:.2}",
        mapped as f64 / n as f64,
        n as f64 / secs / 1000.0
    );
}

fn cmd_eval(args: &[String]) {
    let sam = flag(args, "--sam").expect("--sam");
    let truthp = flag(args, "--truth").expect("--truth");
    let slack: i32 = flag(args, "--slack").and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut truth = std::collections::HashMap::new();
    let raw = std::fs::read_to_string(truthp).expect("truth");
    for (i, line) in raw.lines().enumerate() {
        if i == 0 && line.starts_with("qname") {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        truth.insert(
            f[0].to_string(),
            (f[1].to_string(), f[2].parse::<i32>().unwrap_or(0), f[3].parse::<i32>().unwrap_or(0)),
        );
    }
    let n = truth.len();
    let mut mapped = 0usize;
    let mut correct = 0usize;
    let sam_raw = std::fs::read_to_string(sam).expect("sam");
    for line in sam_raw.lines() {
        if line.starts_with('@') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        let Some(t) = truth.get(f[0]) else { continue };
        let flag: i32 = f[1].parse().unwrap_or(4);
        if flag & 4 != 0 || f[2] == "*" {
            continue;
        }
        mapped += 1;
        let strand = if flag & 16 != 0 { 1 } else { 0 };
        let pos0: i32 = f[3].parse::<i32>().unwrap_or(0) - 1;
        if f[2] == t.0 && strand == t.2 && (pos0 - t.1).abs() <= slack {
            correct += 1;
        }
    }
    println!(
        "n={n} mapped={mapped} correct={correct} map={:.4} acc={:.4} prec={:.4}",
        mapped as f64 / n as f64,
        correct as f64 / n as f64,
        if mapped > 0 { correct as f64 / mapped as f64 } else { 0.0 }
    );
}

fn cmd_eval_seq(args: &[String]) {
    let sam = flag(args, "--sam").expect("--sam");
    let truthp = flag(args, "--truth").expect("--truth");
    let idxp = flag(args, "--index").expect("--index");
    let slack: i32 = flag(args, "--slack").and_then(|s| s.parse().ok()).unwrap_or(10);
    let idx = CompactIndex::load(Path::new(idxp)).expect("idx");
    let mut truth = std::collections::HashMap::new();
    let raw = std::fs::read_to_string(truthp).expect("truth");
    for (i, line) in raw.lines().enumerate() {
        if i == 0 && line.starts_with("qname") {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        truth.insert(
            f[0].to_string(),
            (f[1].to_string(), f[2].parse::<i32>().unwrap_or(0), f[3].parse::<i32>().unwrap_or(0)),
        );
    }
    let n = truth.len();
    let mut mapped = 0usize;
    let mut correct = 0usize;
    let sam_raw = std::fs::read_to_string(sam).expect("sam");
    for line in sam_raw.lines() {
        if line.starts_with('@') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 11 {
            continue;
        }
        let Some(t) = truth.get(f[0]) else { continue };
        let flag: i32 = f[1].parse().unwrap_or(4);
        if flag & 4 != 0 || f[2] == "*" {
            continue;
        }
        mapped += 1;
        let strand = if flag & 16 != 0 { 1 } else { 0 };
        let pos0: i32 = f[3].parse::<i32>().unwrap_or(0) - 1;
        let mut ok = f[2] == t.0 && strand == t.2 && (pos0 - t.1).abs() <= slack;
        if !ok {
            ok = windows_equal(&idx, t, f[2], pos0, strand, f[9].len());
        }
        if ok {
            correct += 1;
        }
    }
    println!(
        "n={n} mapped={mapped} correct={correct} map={:.4} acc={:.4} prec={:.4} (seq-eq)",
        mapped as f64 / n as f64,
        correct as f64 / n as f64,
        if mapped > 0 { correct as f64 / mapped as f64 } else { 0.0 }
    );
}

fn windows_equal(
    idx: &CompactIndex,
    t: &(String, i32, i32),
    chrom: &str,
    pos: i32,
    strand: i32,
    length: usize,
) -> bool {
    let names = &idx.genome.names;
    let Some(tid) = names.iter().position(|n| n == &t.0) else {
        return false;
    };
    let Some(aid) = names.iter().position(|n| n == chrom) else {
        return false;
    };
    let t0 = idx.genome.offsets[tid] + t.1 as i64;
    let a0 = idx.genome.offsets[aid] + pos as i64;
    let tl = idx.genome.chrom_len[tid];
    let al = idx.genome.chrom_len[aid];
    if t0 < 0 || a0 < 0 {
        return false;
    }
    if t0 + length as i64 > idx.genome.offsets[tid] + tl {
        return false;
    }
    if a0 + length as i64 > idx.genome.offsets[aid] + al {
        return false;
    }
    let tw = &idx.genome.seq[t0 as usize..t0 as usize + length];
    let aw = &idx.genome.seq[a0 as usize..a0 as usize + length];
    if strand == t.2 {
        tw == aw
    } else {
        let rc: Vec<u8> = aw.iter().rev().map(|&b| if b < 4 { 3 - b } else { 4 }).collect();
        tw == rc.as_slice()
    }
}

fn cmd_debug(args: &[String]) {
    let idxp = flag(args, "--index").expect("--index");
    let fq = flag(args, "--reads").expect("--reads");
    let name = flag(args, "--name").expect("--name");
    let idx = CompactIndex::load(Path::new(idxp)).expect("load");
    let reads = load_fastq(fq, 0, None).expect("fq");
    let Some(r) = reads.iter().find(|r| r.name == name) else {
        eprintln!("read {name} not found");
        return;
    };
    let (u, m, mm, best) = idx.debug_votes(&r.seq, true);
    let rc: Vec<u8> = r
        .seq
        .iter()
        .rev()
        .map(|&b| if b < 4 { 3 - b } else { 4 })
        .collect();
    let (ur, mr, mmr, bestr) = idx.debug_votes(&rc, true);
    let ham = best.map(|(st, _)| idx.nearby_ham(st, &r.seq));
    let hamr = bestr.map(|(st, _)| idx.nearby_ham(st, &rc));
    eprintln!(
        "{name} L={} + unique={u} multi={m} mm={mm} best={best:?} ham={ham:?}  - unique={ur} multi={mr} mm={mmr} best={bestr:?} ham={hamr:?}",
        r.seq.len()
    );
    eprintln!("  cpu_rescue={:?}", idx.cpu_rescue(&r.seq, DEFAULT_MAX_HAM));
}

fn cmd_selftest() {
    let samples = [0u64, 1, 2, 123456789, (1u64 << 40) + 99];
    let expect = [0u32, 1126469479, 2252938959, 2107965528, 3910297067];
    for (x, e) in samples.into_iter().zip(expect) {
        let r = fingerprint32(x);
        assert_eq!(r, e, "rust fp mismatch {x}");
        #[cfg(feature = "cuda")]
        {
            let c = fingerprint32_cuda_host(x);
            assert_eq!(c, e, "cuda host fp mismatch {x}");
        }
    }
    eprintln!("fingerprint selftest OK");
}
