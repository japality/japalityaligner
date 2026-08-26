use crate::index::CompactIndex;
use std::os::raw::c_int;

#[repr(C)]
struct TlGpu {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn tl_gpu_create(
        genome: *const u8,
        g: c_int,
        keys: *const u32,
        pos: *const i32,
        nkeys: c_int,
        mkeys: *const u32,
        moff: *const i32,
        mpos: *const i32,
        nmkeys: c_int,
        chrom_off: *const i32,
        chrom_len: *const i32,
        nchrom: c_int,
    ) -> *mut TlGpu;
    fn tl_gpu_destroy(g: *mut TlGpu);
    fn tl_gpu_map(
        g: *mut TlGpu,
        reads: *const u8,
        b: c_int,
        stride: c_int,
        k: c_int,
        s: c_int,
        max_ham: c_int,
        do_multi: c_int,
        do_mm: c_int,
        start: *mut i32,
        ham: *mut i32,
        nv: *mut i32,
        strand: *mut i32,
    ) -> c_int;
    fn tl_fp32_host(x: u64) -> u32;
}

pub fn fingerprint32_cuda_host(x: u64) -> u32 {
    unsafe { tl_fp32_host(x) }
}

pub struct GpuMapper {
    ptr: *mut TlGpu,
    pub k: i32,
    pub s: i32,
    chrom_off: Vec<i32>,
    chrom_len: Vec<i32>,
}

unsafe impl Send for GpuMapper {}

impl GpuMapper {
    pub fn new(index: &CompactIndex) -> Result<Self, String> {
        let chrom_off: Vec<i32> = index.genome.offsets.iter().map(|&x| x as i32).collect();
        let chrom_len: Vec<i32> = index.genome.chrom_len.iter().map(|&x| x as i32).collect();
        let ptr = unsafe {
            tl_gpu_create(
                index.genome.seq.as_ptr(),
                index.genome.seq.len() as c_int,
                index.unique_keys.as_ptr(),
                index.unique_pos.as_ptr(),
                index.unique_keys.len() as c_int,
                index.multi_keys.as_ptr(),
                index.multi_off.as_ptr(),
                index.multi_pos.as_ptr(),
                index.multi_keys.len() as c_int,
                chrom_off.as_ptr(),
                chrom_len.as_ptr(),
                chrom_off.len() as c_int,
            )
        };
        if ptr.is_null() {
            return Err("tl_gpu_create failed (CUDA malloc/copy)".into());
        }
        Ok(Self {
            ptr,
            k: index.k as i32,
            s: index.s as i32,
            chrom_off,
            chrom_len,
        })
    }

    pub fn map_batch(
        &mut self,
        reads: &[u8],
        batch: usize,
        stride: usize,
        max_ham: i32,
        do_multi: bool,
        do_mm: bool,
        start: &mut [i32],
        ham: &mut [i32],
        nv: &mut [i32],
        strand: &mut [i32],
    ) -> Result<(), String> {
        let _ = (&self.chrom_off, &self.chrom_len);
        let rc = unsafe {
            tl_gpu_map(
                self.ptr,
                reads.as_ptr(),
                batch as c_int,
                stride as c_int,
                self.k,
                self.s,
                max_ham,
                do_multi as c_int,
                do_mm as c_int,
                start.as_mut_ptr(),
                ham.as_mut_ptr(),
                nv.as_mut_ptr(),
                strand.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("tl_gpu_map failed: {rc}"))
        } else {
            Ok(())
        }
    }
}

impl Drop for GpuMapper {
    fn drop(&mut self) {
        unsafe { tl_gpu_destroy(self.ptr) }
    }
}
