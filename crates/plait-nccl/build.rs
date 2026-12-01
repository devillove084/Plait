use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    prepare_ppu_peer_image();
    println!("cargo:rerun-if-changed=src/persistent.cu");
    println!("cargo:rustc-check-cfg=cfg(plait_persistent_cubin)");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cubin = out.join("persistent.cubin");
    let nvcc = if Path::new("/opt/cuda129/bin/nvcc").exists() {
        "/opt/cuda129/bin/nvcc"
    } else {
        "/usr/local/cuda/bin/nvcc"
    };
    let status = Command::new(nvcc)
        .args(["-cubin", "-O3", "-arch=sm_86"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/persistent.cu"))
        .arg("-o")
        .arg(&cubin)
        .status();
    if let Ok(status) = status {
        if status.success() {
            println!("cargo:rustc-cfg=plait_persistent_cubin");
            println!("cargo:rustc-env=PLAIT_PERSISTENT_CUBIN={}", cubin.display());
            return;
        }
    }
    eprintln!("plait-nccl: persistent cubin compilation unavailable");
}

fn prepare_ppu_peer_image() {
    println!("cargo:rustc-check-cfg=cfg(plait_ppu_peer_image)");
    println!("cargo:rerun-if-changed=src/peer/peer_sum.hg");
    for variable in ["PLAIT_PPU_PEER_IMAGE", "PLAIT_PPU_HGCC", "PPU_SDK"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }

    let image = if let Some(path) = env::var_os("PLAIT_PPU_PEER_IMAGE") {
        let path = PathBuf::from(path)
            .canonicalize()
            .expect("PLAIT_PPU_PEER_IMAGE must name a readable file");
        println!("cargo:rerun-if-changed={}", path.display());
        path
    } else {
        let compiler = env::var_os("PLAIT_PPU_HGCC")
            .map(PathBuf::from)
            .or_else(|| env::var_os("PPU_SDK").map(|sdk| PathBuf::from(sdk).join("bin/hgcc")));
        let Some(compiler) = compiler else {
            return;
        };
        let path = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("peer_sum.fatbin");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/peer/peer_sum.hg");
        let status = Command::new(compiler)
            .args(["-O3", "-fatbin"])
            .arg(source)
            .arg("-o")
            .arg(&path)
            .status();
        if !status.is_ok_and(|status| status.success()) {
            println!("cargo:warning=PPU peer kernel compilation unavailable");
            return;
        }
        path
    };
    println!("cargo:rustc-cfg=plait_ppu_peer_image");
    println!("cargo:rustc-env=PLAIT_PPU_PEER_IMAGE={}", image.display());
}
