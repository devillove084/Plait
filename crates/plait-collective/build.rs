use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/collective.cu");
    println!("cargo:rerun-if-env-changed=PLAIT_NVCC");
    println!("cargo:rerun-if-env-changed=PLAIT_CUDA_ARCH");
    println!("cargo:rustc-check-cfg=cfg(plait_collective_image)");

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let arch = detect_arch();
    let Some(nvcc) = select_nvcc(&arch) else {
        eprintln!("plait-collective: nvcc not found; using NVRTC fallback");
        return;
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let image = out.join("collective.fatbin");
    let virtual_arch = arch.replacen("sm_", "compute_", 1);
    // Keep native code for the build target and portable PTX for compatible
    // devices on other workers loading the same library.
    let native = format!("--generate-code=arch={virtual_arch},code={arch}");
    let status = Command::new(&nvcc)
        .args([
            "-fatbin",
            "-O3",
            &native,
            "--generate-code=arch=compute_80,code=compute_80",
        ])
        .arg(manifest.join("src/collective.cu"))
        .arg("-o")
        .arg(&image)
        .status();
    match status {
        Ok(status) if status.success() => {
            println!("cargo:rustc-cfg=plait_collective_image");
            println!("cargo:rustc-env=PLAIT_COLLECTIVE_IMAGE={}", image.display());
        }
        _ => eprintln!("plait-collective: kernel image compilation failed; using NVRTC fallback"),
    }
}

fn detect_arch() -> String {
    if let Ok(value) = env::var("PLAIT_CUDA_ARCH") {
        return value;
    }
    if let Ok(output) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if output.status.success() {
            if let Some(line) = String::from_utf8_lossy(&output.stdout).lines().next() {
                let cap = line.trim().replace('.', "");
                if !cap.is_empty() {
                    return format!("sm_{cap}");
                }
            }
        }
    }
    "sm_80".to_owned()
}

fn select_nvcc(arch: &str) -> Option<PathBuf> {
    if let Ok(path) = env::var("PLAIT_NVCC") {
        return Some(PathBuf::from(path));
    }
    let candidates: &[&str] = if arch.starts_with("sm_8") {
        &[
            "/opt/cuda129/bin/nvcc",
            "/usr/local/cuda/bin/nvcc",
            "/usr/local/cuda-13.2/bin/nvcc",
        ]
    } else {
        &[
            "/usr/local/cuda/bin/nvcc",
            "/usr/local/cuda-13.2/bin/nvcc",
            "/opt/cuda129/bin/nvcc",
        ]
    };
    for candidate in candidates {
        let path = Path::new(candidate);
        if path.exists() {
            return Some(path.to_path_buf());
        }
    }
    None
}
