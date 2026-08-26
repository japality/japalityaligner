# JapalityAligner

**A memory-frugal short-read aligner for GPU and resource-constrained hosts.**

JapalityAligner is a DNA short-read aligner written in Rust. The index is an
asymmetric open-syncmer fingerprint table (no BWT): sparse on the reference,
dense at query time, with genome k-mer confirmation to remove hash collisions,
then top-K Hamming selection across strands. CUDA is available on NVIDIA
desktops; Vulkan compute covers Adreno, Mali, and other GPU hosts. A CPU path
is used when no GPU backend is compiled or detected.

This repository is the command-line program. It is a sibling of
[JapalitySplice](https://github.com/japality/japalitysplice), which is the
splice-aware RNA-Seq aligner in the same product line.

---

## License

This project is licensed under the [MIT License](LICENSE).

Copyright © 2026 Japality Limited.

---

## Features

| Feature | Description |
|---|---|
| **Open-syncmer index** | Default `k=21 s=12`; occupancy-1 keys in a sorted u32 fingerprint table |
| **Asymmetric query** | Every valid read k-mer (and reverse complement) is looked up, not only query-side syncmers |
| **Collision confirm** | A fingerprint hit is accepted only if the packed genome k-mer matches |
| **Rescue** | Multi-hit overflow, 1-mismatch ball, and banded Levenshtein for mid-read indels |
| **CUDA / Vulkan / CPU** | Compile-time features; runtime fallback when a GPU is absent |
| **C ABI** | `japality_aligner_*` symbols for other hosts |
| **SAM output** | Standard SAM 1.6 |

## Build

```bash
# CPU
cargo build --release

# NVIDIA CUDA (nvcc required; default toolkit path /usr/local/cuda-12.5)
cargo build --release --features cuda

# Vulkan compute
cargo build --release --features vulkan
```

The binary is `target/release/japality-aligner`.

## Usage

```bash
# Build an index
japality-aligner index --ref genome.fa --out genome.jlidx

# Map reads
japality-aligner map --index genome.jlidx --reads reads.fq --out mapped.sam

# Fingerprint self-test
japality-aligner selftest

# Optional: limit reads or Hamming threshold
japality-aligner map --index genome.jlidx --reads reads.fq --out mapped.sam --max-reads 20000 --max-ham 8
```

`eval` / `eval-seq` compare a SAM against a truth TSV (`qname chrom pos strand ...`).

## Default configuration

`open_syncmer k=21 s=12 max_occ=32 fingerprint32 max_hamming=8`.

The on-disk index uses the `.jlidx` extension. New files write magic `JALI2`; older `TOPA2` / `.tlidx` files still load.

## Project structure

```
japalityaligner/
├── Cargo.toml
├── LICENSE
├── README.md
├── build.rs
├── cuda/kernels.cu
├── vulkan/map.wgsl
└── src/
    ├── lib.rs
    ├── main.rs
    ├── index.rs
    ├── encode.rs
    ├── align.rs
    ├── io.rs
    ├── gpu.rs
    ├── vkmap.rs
    ├── demo.rs
    └── ffi.rs
```

## Contributing

Bug reports and pull requests are welcome on [GitHub](https://github.com/japality/japalityaligner).
Please note that contributions are accepted under the MIT license.

## Contact

- **Japality Limited** — Hong Kong
- Email: info@japality.com
