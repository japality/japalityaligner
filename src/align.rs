//! Hamming plus a small banded Levenshtein fallback.

pub fn hamming(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut h = (a.len().abs_diff(b.len())) as i32;
    for i in 0..n {
        if a[i] != b[i] || a[i] > 3 || b[i] > 3 {
            h += 1;
        }
    }
    h
}

pub fn banded_edit(a: &[u8], b: &[u8], band: i32) -> i32 {
    let n = a.len();
    let m = b.len();
    if (n as i32 - m as i32).abs() > band {
        return band + 1;
    }
    let inf = (band + 1) as i16;
    let mut prev = vec![inf; m + 1];
    let mut curr = vec![inf; m + 1];
    for j in 0..=m.min(band as usize) {
        prev[j] = j as i16;
    }
    for i in 1..=n {
        let lo = 1.max(i as i32 - band) as usize;
        let hi = m.min((i as i32 + band) as usize);
        curr.fill(inf);
        if lo == 1 {
            curr[0] = i as i16;
        }
        let ai = a[i - 1];
        for j in lo..=hi {
            let cost = if ai == b[j - 1] && ai < 4 { 0 } else { 1 };
            let del = prev[j].saturating_add(1);
            let ins = curr[j - 1].saturating_add(1);
            let sub = prev[j - 1].saturating_add(cost);
            curr[j] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m] as i32
}

pub fn rc_seq(read: &[u8]) -> Vec<u8> {
    read.iter().rev().map(|&b| if b < 4 { 3 - b } else { 4 }).collect()
}

pub fn verify_edit(genome: &[u8], start: i32, read: &[u8], strand: i32, max_ham: i32) -> Option<i32> {
    if start < 0 {
        return None;
    }
    let q: Vec<u8> = if strand != 0 { rc_seq(read) } else { read.to_vec() };
    let s = start as usize;
    if s + q.len() > genome.len() {
        return None;
    }
    let refw = &genome[s..s + q.len()];
    let ham = hamming(&q, refw);
    if ham <= max_ham {
        return Some(ham);
    }
    let ed = banded_edit(&q, refw, 4);
    if ed <= max_ham + 1 {
        Some(ed)
    } else {
        None
    }
}
