// Unique-first short-read map. One invocation = one read.
// u64 is emulated as vec2<u32> (lo, hi) so Adreno/Mali need no shaderInt64.

struct Params {
    g: u32,
    nkeys: u32,
    nchrom: u32,
    batch: u32,
    stride: u32,
    k: u32,
    s: u32,
    max_ham: i32,
}

struct OutRec {
    start: i32,
    ham: i32,
    nv: i32,
    strand: i32,
}

@group(0) @binding(0) var<storage, read> genome: array<u32>;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> upos: array<i32>;
@group(0) @binding(3) var<storage, read> coff: array<i32>;
@group(0) @binding(4) var<storage, read> clen: array<i32>;
@group(0) @binding(5) var<storage, read> reads: array<u32>;
@group(0) @binding(6) var<storage, read_write> outp: array<OutRec>;
@group(0) @binding(7) var<uniform> params: Params;

const MAX_L: u32 = 160u;
const MAX_VOTES: u32 = 96u;
const TOP_K: u32 = 8u;
const GOLD_LO: u32 = 0x7F4A7C15u;
const GOLD_HI: u32 = 0x9E3779B9u;

fn get_u8(data: ptr<storage, array<u32>, read>, i: u32) -> u32 {
    let w = (*data)[i / 4u];
    return (w >> ((i % 4u) * 8u)) & 255u;
}

fn shl2(x: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(x.x << 2u, (x.y << 2u) | (x.x >> 30u));
}

fn shr64(x: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return x; }
    if (n >= 32u) { return vec2<u32>(x.y >> (n - 32u), 0u); }
    return vec2<u32>((x.x >> n) | (x.y << (32u - n)), x.y >> n);
}

fn xor64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x ^ b.x, a.y ^ b.y);
}

fn mul32(x: u32, y: u32) -> vec2<u32> {
    let x0 = x & 0xFFFFu;
    let x1 = x >> 16u;
    let y0 = y & 0xFFFFu;
    let y1 = y >> 16u;
    let p0 = x0 * y0;
    let p1 = x1 * y0;
    let p2 = x0 * y1;
    let p3 = x1 * y1;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | (mid << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    var carry = 0u;
    if (lo < a.x) { carry = 1u; }
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p00 = mul32(a.x, b.x);
    let p01 = mul32(a.x, b.y);
    let p10 = mul32(a.y, b.x);
    let cross = add64(vec2<u32>(0u, p01.x), vec2<u32>(0u, p10.x));
    return add64(p00, cross);
}

fn fp32(x: vec2<u32>) -> u32 {
    var h = xor64(x, shr64(x, 17u));
    h = mul64(h, vec2<u32>(GOLD_LO, GOLD_HI));
    h = xor64(h, shr64(h, 31u));
    return h.x;
}

fn pack_from(data: ptr<storage, array<u32>, read>, len: u32, pos: i32, k: u32) -> vec2<u32> {
    // ok encoded as y==0xFFFFFFFFu on failure via a dummy; callers check a flag separately.
    var x = vec2<u32>(0u, 0u);
    if (pos < 0 || u32(pos) + k > len) {
        return vec2<u32>(0u, 0xFFFFFFFFu);
    }
    for (var i = 0u; i < k; i = i + 1u) {
        let b = get_u8(data, u32(pos) + i);
        if (b > 3u) {
            return vec2<u32>(0u, 0xFFFFFFFFu);
        }
        x = shl2(x);
        x.x = x.x | b;
    }
    return x;
}

fn pack_ok(x: vec2<u32>) -> bool {
    return x.y != 0xFFFFFFFFu;
}

fn bsearch(q: u32) -> i32 {
    var lo = 0;
    var hi = i32(params.nkeys);
    while (lo < hi) {
        let mid = (lo + hi) >> 1;
        if (keys[u32(mid)] < q) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < i32(params.nkeys) && keys[u32(lo)] == q) {
        return lo;
    }
    return -1;
}

fn in_chrom(start: i32, L: u32) -> bool {
    if (start < 0 || params.nchrom == 0u) {
        return false;
    }
    var lo = 0;
    var hi = i32(params.nchrom);
    while (lo + 1 < hi) {
        let mid = (lo + hi) >> 1;
        if (coff[u32(mid)] <= start) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let local = start - coff[u32(lo)];
    return local >= 0 && local + i32(L) <= clen[u32(lo)];
}

fn hamming(start: i32, rd: ptr<function, array<u32, 160>>, L: u32) -> i32 {
    if (start < 0 || u32(start) + L > params.g) {
        return 99;
    }
    var h = 0;
    for (var i = 0u; i < L; i = i + 1u) {
        let a = get_u8(&genome, u32(start) + i);
        let b = (*rd)[i];
        if (a != b || a > 3u || b > 3u) {
            h = h + 1;
        }
    }
    return h;
}

fn nearby(start: i32, rd: ptr<function, array<u32, 160>>, L: u32) -> vec2<i32> {
    var best = 99;
    var best_s = start;
    for (var d = -2; d <= 2; d = d + 1) {
        let h = hamming(start + d, rd, L);
        if (h < best) {
            best = h;
            best_s = start + d;
        }
    }
    return vec2<i32>(best_s, best);
}

fn sort_votes(v: ptr<function, array<i32, 96>>, n: u32) {
    for (var i = 1u; i < n; i = i + 1u) {
        let val = (*v)[i];
        var j = i;
        loop {
            if (j == 0u || (*v)[j - 1u] <= val) { break; }
            (*v)[j] = (*v)[j - 1u];
            j = j - 1u;
        }
        (*v)[j] = val;
    }
}

fn score_strand(rd: ptr<function, array<u32, 160>>, L: u32) -> vec4<i32> {
    // return start, ham, nv, ham2
    var votes: array<i32, 96>;
    var nvo = 0u;
    let k = params.k;
    if (L < k) {
        return vec4<i32>(-1, 99, 0, 99);
    }
    let n = L - k + 1u;
    for (var i = 0u; i < n; i = i + 1u) {
        var km = vec2<u32>(0u, 0u);
        var ok = true;
        for (var t = 0u; t < k; t = t + 1u) {
            let b = (*rd)[i + t];
            if (b > 3u) { ok = false; break; }
            km = shl2(km);
            km.x = km.x | b;
        }
        if (!ok) { continue; }
        let idx = bsearch(fp32(km));
        if (idx < 0) { continue; }
        let gp = upos[u32(idx)];
        let gk = pack_from(&genome, params.g, gp, k);
        if (!pack_ok(gk) || gk.x != km.x || gk.y != km.y) { continue; }
        if (nvo < MAX_VOTES) {
            votes[nvo] = gp - i32(i);
            nvo = nvo + 1u;
        }
    }
    if (nvo == 0u) {
        return vec4<i32>(-1, 99, 0, 99);
    }
    sort_votes(&votes, nvo);
    var cpos: array<i32, 8>;
    var ccnt: array<i32, 8>;
    for (var t = 0u; t < TOP_K; t = t + 1u) { ccnt[t] = 0; }
    var nk = 0u;
    var i = 0u;
    while (i < nvo) {
        var j = i + 1u;
        while (j < nvo && votes[j] - votes[j - 1u] <= 2) {
            j = j + 1u;
        }
        let c = i32(j - i);
        var slot = nk;
        if (nk < TOP_K) {
            nk = nk + 1u;
        } else {
            slot = 0u;
            for (var t = 1u; t < TOP_K; t = t + 1u) {
                if (ccnt[t] < ccnt[slot]) { slot = t; }
            }
            if (c <= ccnt[slot]) {
                i = j;
                continue;
            }
        }
        cpos[slot] = votes[i];
        ccnt[slot] = c;
        i = j;
    }
    var best_s = -1;
    var best_h = 99;
    var best_n = 0;
    var best_h2 = 99;
    for (var t = 0u; t < nk; t = t + 1u) {
        let nh = nearby(cpos[t], rd, L);
        if (!in_chrom(nh.x, L)) { continue; }
        if (nh.y < best_h || (nh.y == best_h && ccnt[t] > best_n)) {
            best_h2 = best_h;
            best_h = nh.y;
            best_n = ccnt[t];
            best_s = nh.x;
        } else if (nh.y < best_h2) {
            best_h2 = nh.y;
        }
    }
    return vec4<i32>(best_s, best_h, best_n, best_h2);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= params.batch) { return; }
    var rd: array<u32, 160>;
    let base = tid * params.stride;
    var L = params.stride;
    if (L > MAX_L) { L = MAX_L; }
    for (var i = 0u; i < L; i = i + 1u) {
        rd[i] = get_u8(&reads, base + i);
    }
    loop {
        if (L == 0u || rd[L - 1u] != 4u) { break; }
        L = L - 1u;
    }
    if (L < params.k) {
        outp[tid] = OutRec(-1, 99, 0, 0);
        return;
    }
    let fw = score_strand(&rd, L);
    var rc: array<u32, 160>;
    for (var i = 0u; i < L; i = i + 1u) {
        let b = rd[L - 1u - i];
        if (b < 4u) { rc[i] = 3u - b; } else { rc[i] = 4u; }
    }
    let rv = score_strand(&rc, L);
    var use_rc = 0;
    var start = fw.x;
    var ham = fw.y;
    var nv = fw.z;
    var ham2 = fw.w;
    if (rv.y < fw.y || (rv.y == fw.y && rv.z > fw.z)) {
        use_rc = 1;
        start = rv.x;
        ham = rv.y;
        nv = rv.z;
        ham2 = rv.w;
    }
    let unique_win = (ham < ham2) || (ham <= 2);
    let exact = (start >= 0 && nv > 0 && ham <= params.max_ham && unique_win && (nv >= 2 || ham == 0));
    let soft = (start >= 0 && nv >= 3 && ham > params.max_ham && ham < ham2);
    if (exact || soft) {
        outp[tid] = OutRec(start, ham, nv, use_rc);
    } else {
        outp[tid] = OutRec(-1, ham, nv, 0);
    }
}
