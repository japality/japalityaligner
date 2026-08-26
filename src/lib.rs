//! JapalityAligner native library: Rust host + CUDA map kernel.
//! C ABI (`japality_aligner_*`) is available for other hosts.

pub mod align;
pub mod demo;
pub mod encode;
pub mod ffi;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod index;
pub mod io;
#[cfg(feature = "vulkan")]
pub mod vkmap;

#[cfg(feature = "cuda")]
use crate::gpu::GpuMapper;
use crate::index::CompactIndex;
use crate::io::{load_fastq, write_sam};
#[cfg(any(feature = "cuda", feature = "vulkan"))]
use crate::io::pack_reads;
#[cfg(feature = "vulkan")]
use crate::vkmap::VulkanMapper;

pub const DEFAULT_K: usize = 21;
pub const DEFAULT_S: usize = 12;
pub const DEFAULT_MAX_OCC: usize = 32;
pub const DEFAULT_MAX_HAM: i32 = 8;
pub const DEFAULT_STRIDE: usize = 160;
pub const DEFAULT_BATCH: usize = 65536;

pub fn backend_name() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        return "cuda";
    }
    #[cfg(feature = "vulkan")]
    if VulkanMapper::available() {
        return "vulkan";
    }
    "cpu"
}

pub struct Mapper {
    pub index: CompactIndex,
    #[cfg(feature = "cuda")]
    gpu: Option<GpuMapper>,
    #[cfg(feature = "vulkan")]
    vk: Option<VulkanMapper>,
}

impl Mapper {
    pub fn from_index(index: CompactIndex) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        let gpu = GpuMapper::new(&index).ok();
        #[cfg(feature = "vulkan")]
        let vk = {
            #[cfg(feature = "cuda")]
            {
                if gpu.is_some() {
                    None
                } else {
                    VulkanMapper::new(&index).ok()
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                VulkanMapper::new(&index).ok()
            }
        };
        Ok(Self {
            index,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "vulkan")]
            vk,
        })
    }

    pub fn map_reads_cpu_only(
        index: &CompactIndex,
        reads: &[io::FastqRead],
        max_ham: i32,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        let n = reads.len();
        let mut start = vec![-1i32; n];
        let mut ham = vec![99i32; n];
        let mut nv = vec![0i32; n];
        let mut strand = vec![0i32; n];
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(n.max(1));
        let chunk = (n + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (start_c, ham_c, nv_c, strand_c, slice) in start
                .chunks_mut(chunk)
                .zip(ham.chunks_mut(chunk))
                .zip(nv.chunks_mut(chunk))
                .zip(strand.chunks_mut(chunk))
                .zip(reads.chunks(chunk))
                .map(|((((a, b), c), d), e)| (a, b, c, d, e))
            {
                scope.spawn(move || {
                    for (i, r) in slice.iter().enumerate() {
                        if let Some((st, h, strd)) = index.cpu_rescue(&r.seq, max_ham) {
                            start_c[i] = st;
                            ham_c[i] = h;
                            nv_c[i] = 2;
                            strand_c[i] = strd;
                        }
                    }
                });
            }
        });
        (start, ham, nv, strand)
    }

    pub fn map_reads(
        &mut self,
        reads: &[io::FastqRead],
        max_ham: i32,
        batch: usize,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>), String> {
        self.map_reads_ex(reads, max_ham, batch, true)
    }

    pub fn map_reads_ex(
        &mut self,
        reads: &[io::FastqRead],
        max_ham: i32,
        batch: usize,
        cpu_rescue: bool,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>), String> {
        let use_accel = {
            #[cfg(feature = "vulkan")]
            {
                if self.vk.is_some() {
                    true
                } else {
                    #[cfg(feature = "cuda")]
                    {
                        self.gpu.is_some()
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        false
                    }
                }
            }
            #[cfg(all(feature = "cuda", not(feature = "vulkan")))]
            {
                self.gpu.is_some()
            }
            #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
            {
                false
            }
        };
        if !use_accel {
            let _ = batch;
            return Ok(Self::map_reads_cpu_only(&self.index, reads, max_ham));
        }
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        {
            return self.map_accel(reads, max_ham, batch, cpu_rescue);
        }
        #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
        {
            let _ = cpu_rescue;
            Ok(Self::map_reads_cpu_only(&self.index, reads, max_ham))
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    fn map_accel(
        &mut self,
        reads: &[io::FastqRead],
        max_ham: i32,
        batch: usize,
        cpu_rescue: bool,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>), String> {
        let n = reads.len();
        let batch = {
            #[cfg(feature = "vulkan")]
            {
                if self.vk.is_some() {
                    batch.min(2048)
                } else {
                    batch
                }
            }
            #[cfg(not(feature = "vulkan"))]
            {
                batch
            }
        };
        let stride = reads.iter().map(|r| r.seq.len()).max().unwrap_or(0).max(1).min(256);
        let packed = pack_reads(reads, stride);
        let mut start = vec![-1i32; n];
        let mut ham = vec![99i32; n];
        let mut nv = vec![0i32; n];
        let mut strand = vec![0i32; n];
        let mut i = 0;
        while i < n {
            let b = (n - i).min(batch);
            let sl = &packed[i * stride..(i + b) * stride];
            self.dispatch(
                sl,
                b,
                stride,
                max_ham,
                false,
                &mut start[i..i + b],
                &mut ham[i..i + b],
                &mut nv[i..i + b],
                &mut strand[i..i + b],
            )?;
            i += b;
        }
        for j in 0..n {
            if start[j] >= 0 && ham[j] > max_ham {
                match crate::align::verify_edit(
                    &self.index.genome.seq,
                    start[j],
                    &reads[j].seq,
                    strand[j],
                    max_ham,
                ) {
                    Some(ed) => ham[j] = ed,
                    None => {
                        start[j] = -1;
                        ham[j] = 99;
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        let leftover: Vec<usize> = (0..n).filter(|&j| start[j] < 0).collect();
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() && !leftover.is_empty() {
            const MM_CAP: usize = 16384;
            for chunk in leftover.chunks(MM_CAP) {
                let mut sub = vec![4u8; chunk.len() * stride];
                for (t, &j) in chunk.iter().enumerate() {
                    sub[t * stride..(t + 1) * stride]
                        .copy_from_slice(&packed[j * stride..(j + 1) * stride]);
                }
                let mut st = vec![-1i32; chunk.len()];
                let mut hh = vec![99i32; chunk.len()];
                let mut nn = vec![0i32; chunk.len()];
                let mut ss = vec![0i32; chunk.len()];
                self.dispatch(&sub, chunk.len(), stride, max_ham, true, &mut st, &mut hh, &mut nn, &mut ss)?;
                for (t, &j) in chunk.iter().enumerate() {
                    if st[t] < 0 {
                        continue;
                    }
                    if hh[t] > max_ham {
                        if let Some(ed) = crate::align::verify_edit(
                            &self.index.genome.seq,
                            st[t],
                            &reads[j].seq,
                            ss[t],
                            max_ham,
                        ) {
                            start[j] = st[t];
                            ham[j] = ed;
                            nv[j] = nn[t];
                            strand[j] = ss[t];
                        }
                    } else {
                        start[j] = st[t];
                        ham[j] = hh[t];
                        nv[j] = nn[t];
                        strand[j] = ss[t];
                    }
                }
            }
        }
        let leftover: Vec<usize> = (0..n).filter(|&j| start[j] < 0).collect();
        const CPU_RESCUE_CAP: usize = 16384;
        if cpu_rescue && !leftover.is_empty() && leftover.len() <= CPU_RESCUE_CAP {
            for j in leftover {
                if let Some((st, h, strd)) = self.index.cpu_rescue(&reads[j].seq, max_ham) {
                    start[j] = st;
                    ham[j] = h;
                    nv[j] = 2;
                    strand[j] = strd;
                }
            }
        }
        Ok((start, ham, nv, strand))
    }

    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    fn dispatch(
        &mut self,
        reads: &[u8],
        batch: usize,
        stride: usize,
        max_ham: i32,
        do_mm: bool,
        start: &mut [i32],
        ham: &mut [i32],
        nv: &mut [i32],
        strand: &mut [i32],
    ) -> Result<(), String> {
        #[cfg(feature = "vulkan")]
        if let Some(vk) = self.vk.as_mut() {
            return vk.map_batch(reads, batch, stride, max_ham, true, do_mm, start, ham, nv, strand);
        }
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.as_mut() {
            return gpu.map_batch(reads, batch, stride, max_ham, true, do_mm, start, ham, nv, strand);
        }
        Err("no accelerator".into())
    }
}

pub fn map_fastq_to_sam(
    index: CompactIndex,
    fq: &str,
    sam: &str,
    max_ham: i32,
    max_reads: Option<usize>,
) -> Result<(usize, usize, f64), String> {
    let reads = load_fastq(fq, 0, max_reads).map_err(|e| e.to_string())?;
    let n = reads.len();
    let mut mapper = Mapper::from_index(index)?;
    let t0 = std::time::Instant::now();
    let (start, ham, nv, strand) = mapper.map_reads(&reads, max_ham, DEFAULT_BATCH)?;
    let secs = t0.elapsed().as_secs_f64();
    let mapped = start.iter().filter(|s| **s >= 0).count();
    write_sam(
        sam,
        &mapper.index.genome,
        &reads,
        &start,
        &ham,
        &nv,
        &strand,
    )
    .map_err(|e| e.to_string())?;
    Ok((n, mapped, secs))
}
