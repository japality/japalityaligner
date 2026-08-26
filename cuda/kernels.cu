// JapalityAligner map kernel: unique-first + leftover multi-hit + 1-mismatch rescue.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const int kMaxL = 256;
static const int kMaxVotes = 192;
static const int kTopK = 32;

struct TlGpu {
    uint8_t* genome;
    uint32_t* keys;
    int32_t* pos;
    uint32_t* mkeys;
    int32_t* moff;
    int32_t* mpos;
    int32_t* chrom_off;
    int32_t* chrom_len;
    uint8_t* reads;
    int32_t *start, *ham, *nv, *strand;
    int G, nkeys, nmkeys, nchrom, read_cap, stride_cap;
};

extern "C" void tl_gpu_destroy(TlGpu* g);

#define CUDA_OK(expr)                                                          \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(_e));                                   \
            return -1;                                                         \
        }                                                                      \
    } while (0)

__device__ __forceinline__ uint32_t fp32(uint64_t x) {
    uint64_t h = x;
    h ^= h >> 17;
    h *= 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    return (uint32_t)h;
}

__device__ int bsearch_u32(const uint32_t* keys, int n, uint32_t q) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (keys[mid] < q)
            lo = mid + 1;
        else
            hi = mid;
    }
    return (lo < n && keys[lo] == q) ? lo : -1;
}

__device__ uint64_t pack_from(const uint8_t* seq, int len, int pos, int k, bool* ok) {
    if (pos < 0 || pos + k > len) {
        *ok = false;
        return 0;
    }
    uint64_t x = 0;
    for (int i = 0; i < k; ++i) {
        uint8_t b = seq[pos + i];
        if (b > 3) {
            *ok = false;
            return 0;
        }
        x = (x << 2) | (uint64_t)b;
    }
    *ok = true;
    return x;
}

__device__ bool is_open_syncmer(uint64_t kmer, int k, int s) {
    int t = (k - s) / 2;
    int npos = k - s + 1;
    uint64_t mask = (1ull << (2 * s)) - 1;
    uint64_t min_v = ~0ull;
    int min_i = 0;
    for (int i = 0; i < npos; ++i) {
        int shift = 2 * (k - s - i);
        uint64_t smer = (kmer >> shift) & mask;
        if (smer < min_v) {
            min_v = smer;
            min_i = i;
        }
    }
    return min_i == t;
}

__device__ uint64_t set_base(uint64_t km, int k, int j, int alt) {
    int sh = 2 * (k - 1 - j);
    return (km & ~(3ull << sh)) | ((uint64_t)alt << sh);
}

__device__ void rc_read(const uint8_t* in, uint8_t* out, int L) {
    for (int i = 0; i < L; ++i) {
        uint8_t b = in[L - 1 - i];
        out[i] = (b < 4) ? (uint8_t)(3 - b) : (uint8_t)4;
    }
}

__device__ int hamming(const uint8_t* genome, int G, int start, const uint8_t* read, int L) {
    if (start < 0 || start + L > G)
        return 99;
    int h = 0;
    for (int i = 0; i < L; ++i) {
        uint8_t a = genome[start + i];
        uint8_t b = read[i];
        if (a != b || a > 3 || b > 3)
            ++h;
    }
    return h;
}

__device__ int nearby_ham(const uint8_t* genome, int G, int start, const uint8_t* read, int L,
                          int* best_s) {
    int best = 99;
    *best_s = start;
    for (int d = -2; d <= 2; ++d) {
        int h = hamming(genome, G, start + d, read, L);
        if (h < best) {
            best = h;
            *best_s = start + d;
        }
    }
    return best;
}

__device__ bool in_chrom(int start, int L, const int32_t* coff, const int32_t* clen, int nchrom) {
    if (start < 0 || nchrom <= 0)
        return false;
    int lo = 0, hi = nchrom;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (coff[mid] <= start)
            lo = mid;
        else
            hi = mid;
    }
    int local = start - coff[lo];
    return local >= 0 && local + L <= clen[lo];
}

__device__ bool confirm_vote(const uint8_t* genome, int G, int32_t gp, uint64_t km, int k, int i,
                             int* vote) {
    bool cok;
    uint64_t gk = pack_from(genome, G, gp, k, &cok);
    if (!cok || gk != km)
        return false;
    *vote = gp - i;
    return true;
}

__device__ int collect_votes(const uint8_t* read, int L, int k, int s, const uint8_t* genome, int G,
                             const uint32_t* keys, const int32_t* pos, int nkeys,
                             const uint32_t* mkeys, const int32_t* moff, const int32_t* mpos,
                             int nmkeys, int do_multi, int do_mm, int* votes) {
    int nvo = 0;
    int N = L - k + 1;
    for (int i = 0; i < N; ++i) {
        bool ok;
        uint64_t km = pack_from(read, L, i, k, &ok);
        if (!ok)
            continue;
        int idx = bsearch_u32(keys, nkeys, fp32(km));
        if (idx >= 0) {
            int v;
            if (confirm_vote(genome, G, pos[idx], km, k, i, &v) && nvo < kMaxVotes)
                votes[nvo++] = v;
        }
        if (do_multi && nmkeys > 0 && is_open_syncmer(km, k, s)) {
            int mi = bsearch_u32(mkeys, nmkeys, fp32(km));
            if (mi >= 0) {
                int a = moff[mi], b = moff[mi + 1];
                for (int t = a; t < b && nvo < kMaxVotes; ++t) {
                    int v;
                    if (confirm_vote(genome, G, mpos[t], km, k, i, &v) && nvo < kMaxVotes)
                        votes[nvo++] = v;
                }
            }
        }
        if (do_mm && is_open_syncmer(km, k, s)) {
            for (int j = 0; j < k && nvo < kMaxVotes; ++j) {
                int orig = (int)((km >> (2 * (k - 1 - j))) & 3ull);
                for (int alt = 0; alt < 4; ++alt) {
                    if (alt == orig)
                        continue;
                    uint64_t nkm = set_base(km, k, j, alt);
                    int xi = bsearch_u32(keys, nkeys, fp32(nkm));
                    if (xi < 0)
                        continue;
                    int v;
                    if (confirm_vote(genome, G, pos[xi], nkm, k, i, &v) && nvo < kMaxVotes)
                        votes[nvo++] = v;
                }
            }
        }
    }
    return nvo;
}

__device__ void sort_ints(int* a, int n) {
    for (int i = 1; i < n; ++i) {
        int v = a[i], j = i;
        while (j > 0 && a[j - 1] > v) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = v;
    }
}

__device__ int clusters(int* sorted, int n, int slack, int* cpos, int* ccnt, int K) {
    int nk = 0;
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && sorted[j] - sorted[j - 1] <= slack)
            ++j;
        int c = j - i;
        int slot = nk;
        if (nk < K)
            ++nk;
        else {
            slot = 0;
            for (int t = 1; t < K; ++t)
                if (ccnt[t] < ccnt[slot])
                    slot = t;
            if (c <= ccnt[slot]) {
                i = j;
                continue;
            }
        }
        cpos[slot] = sorted[i];
        ccnt[slot] = c;
        i = j;
    }
    return nk;
}

__device__ void score_strand(const uint8_t* read, int L, int k, int s, const uint8_t* genome, int G,
                             const uint32_t* keys, const int32_t* pos, int nkeys,
                             const uint32_t* mkeys, const int32_t* moff, const int32_t* mpos,
                             int nmkeys, const int32_t* coff, const int32_t* clen, int nchrom,
                             int max_ham, int do_multi, int do_mm, int* best_start, int* best_ham,
                             int* best_nv, int* best_ham2) {
    int votes[kMaxVotes];
    int nvo = collect_votes(read, L, k, s, genome, G, keys, pos, nkeys, mkeys, moff, mpos, nmkeys,
                            do_multi, do_mm, votes);
    *best_start = -1;
    *best_ham = 99;
    *best_nv = 0;
    *best_ham2 = 99;
    if (nvo == 0)
        return;
    sort_ints(votes, nvo);
    int cpos[kTopK], ccnt[kTopK];
    for (int t = 0; t < kTopK; ++t)
        ccnt[t] = 0;
    int nk = clusters(votes, nvo, 2, cpos, ccnt, kTopK);
    for (int t = 0; t < nk; ++t) {
        int adj, h = nearby_ham(genome, G, cpos[t], read, L, &adj);
        if (!in_chrom(adj, L, coff, clen, nchrom))
            continue;
        if (h < *best_ham || (h == *best_ham && ccnt[t] > *best_nv)) {
            *best_ham2 = *best_ham;
            *best_ham = h;
            *best_nv = ccnt[t];
            *best_start = adj;
        } else if (h < *best_ham2) {
            *best_ham2 = h;
        }
    }
}

__global__ void map_kernel(const uint8_t* reads, int stride, const uint8_t* genome, int G,
                           const uint32_t* keys, const int32_t* upos, int nkeys,
                           const uint32_t* mkeys, const int32_t* moff, const int32_t* mpos,
                           int nmkeys, const int32_t* coff, const int32_t* clen, int nchrom, int B,
                           int k, int s, int max_ham, int do_multi, int do_mm, int32_t* out_start,
                           int32_t* out_ham, int32_t* out_nv, int32_t* out_strand) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B)
        return;
    const uint8_t* rd = reads + (size_t)tid * (size_t)stride;
    int L = stride;
    while (L > 0 && rd[L - 1] == 4)
        --L;
    if (L > kMaxL)
        L = kMaxL;
    if (L < k) {
        out_start[tid] = -1;
        out_ham[tid] = 99;
        out_nv[tid] = 0;
        out_strand[tid] = 0;
        return;
    }

    int sf, hf, nf, h2f;
    score_strand(rd, L, k, s, genome, G, keys, upos, nkeys, mkeys, moff, mpos, nmkeys, coff, clen,
                 nchrom, max_ham, do_multi, do_mm, &sf, &hf, &nf, &h2f);
    uint8_t rc[kMaxL];
    rc_read(rd, rc, L);
    int sr, hr, nr, h2r;
    score_strand(rc, L, k, s, genome, G, keys, upos, nkeys, mkeys, moff, mpos, nmkeys, coff, clen,
                 nchrom, max_ham, do_multi, do_mm, &sr, &hr, &nr, &h2r);

    int use_rc = 0, start = sf, ham = hf, nv = nf, ham2 = h2f;
    if (hr < hf || (hr == hf && nr > nf)) {
        use_rc = 1;
        start = sr;
        ham = hr;
        nv = nr;
        ham2 = h2r;
    }
    int unique_win = (ham < ham2) || (ham <= 2);
    int exact = (start >= 0 && nv > 0 && ham <= max_ham && unique_win && (nv >= 2 || ham == 0));
    int soft = (start >= 0 && nv >= 3 && ham > max_ham && ham < ham2);
    int ok = exact || soft || (do_mm && start >= 0 && nv > 0 && ham <= max_ham);
    if (ok) {
        out_start[tid] = start;
        out_ham[tid] = ham;
        out_nv[tid] = nv;
        out_strand[tid] = use_rc;
    } else {
        out_start[tid] = -1;
        out_ham[tid] = ham;
        out_nv[tid] = nv;
        out_strand[tid] = 0;
    }
}

extern "C" TlGpu* tl_gpu_create(const uint8_t* genome, int G, const uint32_t* keys,
                                const int32_t* pos, int nkeys, const uint32_t* mkeys,
                                const int32_t* moff, const int32_t* mpos, int nmkeys,
                                const int32_t* chrom_off, const int32_t* chrom_len, int nchrom) {
    TlGpu* g = new TlGpu();
    memset(g, 0, sizeof(*g));
    g->G = G;
    g->nkeys = nkeys;
    g->nmkeys = nmkeys;
    g->nchrom = nchrom;
    auto fail = [&]() {
        tl_gpu_destroy(g);
        return (TlGpu*)nullptr;
    };
    if (cudaMalloc(&g->genome, (size_t)G) != cudaSuccess)
        return fail();
    if (cudaMalloc(&g->keys, (size_t)nkeys * 4) != cudaSuccess)
        return fail();
    if (cudaMalloc(&g->pos, (size_t)nkeys * 4) != cudaSuccess)
        return fail();
    if (nmkeys > 0) {
        if (cudaMalloc(&g->mkeys, (size_t)nmkeys * 4) != cudaSuccess)
            return fail();
        if (cudaMalloc(&g->moff, (size_t)(nmkeys + 1) * 4) != cudaSuccess)
            return fail();
        int nmp = moff[nmkeys];
        if (cudaMalloc(&g->mpos, (size_t)nmp * 4) != cudaSuccess)
            return fail();
        cudaMemcpy(g->mkeys, mkeys, (size_t)nmkeys * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(g->moff, moff, (size_t)(nmkeys + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(g->mpos, mpos, (size_t)nmp * 4, cudaMemcpyHostToDevice);
    }
    if (cudaMalloc(&g->chrom_off, (size_t)nchrom * 4) != cudaSuccess)
        return fail();
    if (cudaMalloc(&g->chrom_len, (size_t)nchrom * 4) != cudaSuccess)
        return fail();
    cudaMemcpy(g->genome, genome, (size_t)G, cudaMemcpyHostToDevice);
    cudaMemcpy(g->keys, keys, (size_t)nkeys * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g->pos, pos, (size_t)nkeys * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g->chrom_off, chrom_off, (size_t)nchrom * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g->chrom_len, chrom_len, (size_t)nchrom * 4, cudaMemcpyHostToDevice);
    return g;
}

extern "C" void tl_gpu_destroy(TlGpu* g) {
    if (!g)
        return;
    cudaFree(g->genome);
    cudaFree(g->keys);
    cudaFree(g->pos);
    cudaFree(g->mkeys);
    cudaFree(g->moff);
    cudaFree(g->mpos);
    cudaFree(g->chrom_off);
    cudaFree(g->chrom_len);
    cudaFree(g->reads);
    cudaFree(g->start);
    cudaFree(g->ham);
    cudaFree(g->nv);
    cudaFree(g->strand);
    delete g;
}

extern "C" int tl_gpu_map(TlGpu* g, const uint8_t* reads, int B, int stride, int k, int s,
                          int max_ham, int do_multi, int do_mm, int32_t* start, int32_t* ham,
                          int32_t* nv, int32_t* strand) {
    if (!g || B <= 0)
        return -1;
    size_t rbytes = (size_t)B * (size_t)stride;
    if (B > g->read_cap || stride > g->stride_cap) {
        cudaFree(g->reads);
        cudaFree(g->start);
        cudaFree(g->ham);
        cudaFree(g->nv);
        cudaFree(g->strand);
        CUDA_OK(cudaMalloc(&g->reads, rbytes));
        CUDA_OK(cudaMalloc(&g->start, (size_t)B * 4));
        CUDA_OK(cudaMalloc(&g->ham, (size_t)B * 4));
        CUDA_OK(cudaMalloc(&g->nv, (size_t)B * 4));
        CUDA_OK(cudaMalloc(&g->strand, (size_t)B * 4));
        g->read_cap = B;
        g->stride_cap = stride;
    }
    CUDA_OK(cudaMemcpy(g->reads, reads, rbytes, cudaMemcpyHostToDevice));
    int threads = 128;
    int blocks = (B + threads - 1) / threads;
    map_kernel<<<blocks, threads>>>(g->reads, stride, g->genome, g->G, g->keys, g->pos, g->nkeys,
                                    g->mkeys, g->moff, g->mpos, g->nmkeys, g->chrom_off,
                                    g->chrom_len, g->nchrom, B, k, s, max_ham, do_multi, do_mm,
                                    g->start, g->ham, g->nv, g->strand);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(start, g->start, (size_t)B * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ham, g->ham, (size_t)B * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(nv, g->nv, (size_t)B * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(strand, g->strand, (size_t)B * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" uint32_t tl_fp32_host(uint64_t x) {
    uint64_t h = x;
    h ^= h >> 17;
    h *= 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    return (uint32_t)h;
}
