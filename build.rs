use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda-12.5/bin/nvcc".into());
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cu = manifest.join("cuda/kernels.cu");
    let obj = out.join("kernels.o");
    let st = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-gencode",
            "arch=compute_80,code=compute_80",
            "-Xcompiler",
            "-fPIC",
            "-c",
        ])
        .arg(&cu)
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("failed to spawn nvcc");
    assert!(st.success(), "nvcc failed");

    println!("cargo:rustc-link-arg={}", obj.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda-12.5/lib64");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed={}", cu.display());
}
