use crate::encode::{decode_seq, encode_base, ConcatGenome, PAD};

pub struct FastqRead {
    pub name: String,
    pub seq: Vec<u8>,
}

pub fn load_fastq(path: &str, cap_len: usize, max_reads: Option<usize>) -> std::io::Result<Vec<FastqRead>> {
    let raw = if path.ends_with(".gz") {
        use std::process::{Command, Stdio};
        let out = Command::new("gzip")
            .args(["-dc", path])
            .stdout(Stdio::piped())
            .output()?;
        out.stdout
    } else {
        std::fs::read(path)?
    };
    let mut reads = Vec::new();
    let mut lines = raw.split(|&c| c == b'\n');
    while let Some(name) = lines.next() {
        if name.is_empty() {
            break;
        }
        let Some(seq) = lines.next() else { break };
        let _ = lines.next();
        let _ = lines.next();
        let n = name
            .iter()
            .skip(1)
            .take_while(|c| **c != b' ' && **c != b'\t' && **c != b'\r')
            .copied()
            .collect::<Vec<_>>();
        let mut enc: Vec<u8> = seq
            .iter()
            .copied()
            .filter(|c| *c != b'\r')
            .map(encode_base)
            .collect();
        if cap_len > 0 && enc.len() > cap_len {
            enc.truncate(cap_len);
        }
        if enc.len() < 40 {
            continue;
        }
        reads.push(FastqRead {
            name: String::from_utf8_lossy(&n).into_owned(),
            seq: enc,
        });
        if max_reads.is_some_and(|m| reads.len() >= m) {
            break;
        }
    }
    Ok(reads)
}

pub fn pack_reads(reads: &[FastqRead], stride: usize) -> Vec<u8> {
    let mut buf = vec![PAD; reads.len() * stride];
    for (i, r) in reads.iter().enumerate() {
        let n = r.seq.len().min(stride);
        buf[i * stride..i * stride + n].copy_from_slice(&r.seq[..n]);
    }
    buf
}

pub fn write_sam(
    path: &str,
    genome: &ConcatGenome,
    reads: &[FastqRead],
    start: &[i32],
    ham: &[i32],
    nv: &[i32],
    strand: &[i32],
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "@HD\tVN:1.6\tSO:unsorted")?;
    for (n, ln) in genome.names.iter().zip(genome.chrom_len.iter()) {
        writeln!(f, "@SQ\tSN:{n}\tLN:{ln}")?;
    }
    writeln!(
        f,
        "@PG\tID:japalityaligner\tPN:JapalityAligner\tVN:{}",
        env!("CARGO_PKG_VERSION")
    )?;
    for i in 0..reads.len() {
        let mapped = start[i] >= 0;
        let (rname, pos, flag, mapq, cigar) = if mapped {
            if let Some((cid, local)) = genome.local_coord(start[i]) {
                let flag = if strand[i] != 0 { 16 } else { 0 };
                let mq = if ham[i] == 0 && nv[i] >= 2 { 60 } else { 20 };
                (
                    genome.names[cid].as_str(),
                    local + 1,
                    flag,
                    mq,
                    format!("{}M", reads[i].seq.len()),
                )
            } else {
                ("*", 0, 4, 0, "*".into())
            }
        } else {
            ("*", 0, 4, 0, "*".into())
        };
        let seqs = decode_seq(&reads[i].seq);
        let qual = "I".repeat(reads[i].seq.len());
        writeln!(
            f,
            "{}\t{flag}\t{rname}\t{pos}\t{mapq}\t{cigar}\t*\t0\t0\t{seqs}\t{qual}",
            reads[i].name
        )?;
    }
    Ok(())
}
