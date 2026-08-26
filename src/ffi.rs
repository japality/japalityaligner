//! C ABI for other hosts.
use crate::demo::{run_synthetic, selftest};
use crate::encode::ConcatGenome;
use crate::index::CompactIndex;
use crate::map_fastq_to_sam;
use crate::{backend_name, DEFAULT_K, DEFAULT_MAX_HAM, DEFAULT_MAX_OCC, DEFAULT_S};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

#[no_mangle]
pub extern "C" fn japality_aligner_backend() -> *mut c_char {
    CString::new(backend_name()).unwrap().into_raw()
}

#[no_mangle]
pub extern "C" fn japality_aligner_selftest() -> c_int {
    if selftest() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn japality_aligner_demo_run(out_json: *mut c_char, cap: c_int) -> c_int {
    if out_json.is_null() || cap < 32 {
        return -1;
    }
    let json = match run_synthetic() {
        Ok(r) => r.to_json(),
        Err(_) => return -2,
    };
    let bytes = json.as_bytes();
    if bytes.len() + 1 > cap as usize {
        return -3;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_json as *mut u8, bytes.len());
        *out_json.add(bytes.len()) = 0;
    }
    0
}

#[no_mangle]
pub extern "C" fn japality_aligner_index_build(ref_fa: *const c_char, out_idx: *const c_char) -> c_int {
    let Some(rf) = cstr(ref_fa) else { return -1 };
    let Some(out) = cstr(out_idx) else { return -1 };
    let g = match ConcatGenome::load_fasta(&rf) {
        Ok(g) => g,
        Err(_) => return -2,
    };
    let idx = CompactIndex::build(g, DEFAULT_K, DEFAULT_S, DEFAULT_MAX_OCC);
    match idx.save(std::path::Path::new(&out)) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn japality_aligner_map_file(
    idx_path: *const c_char,
    fq_path: *const c_char,
    sam_path: *const c_char,
) -> c_int {
    let Some(ip) = cstr(idx_path) else { return -1 };
    let Some(fq) = cstr(fq_path) else { return -1 };
    let Some(sam) = cstr(sam_path) else { return -1 };
    let idx = match CompactIndex::load(std::path::Path::new(&ip)) {
        Ok(i) => i,
        Err(_) => return -2,
    };
    match map_fastq_to_sam(idx, &fq, &sam, DEFAULT_MAX_HAM, None) {
        Ok(_) => 0,
        Err(_) => -3,
    }
}

#[no_mangle]
pub extern "C" fn japality_aligner_version() -> *mut c_char {
    CString::new(env!("CARGO_PKG_VERSION")).unwrap().into_raw()
}

#[no_mangle]
pub extern "C" fn japality_aligner_string_free(p: *mut c_char) {
    if !p.is_null() {
        unsafe {
            let _ = CString::from_raw(p);
        }
    }
}

fn cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p).to_str().ok().map(|s| s.to_string()) }
}
