fn main() {
    #[cfg(target_os = "windows")]
    {
        let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("audio-daemon.exe.manifest");
        println!("cargo:rerun-if-changed={}", manifest.display());
        println!("cargo:rustc-link-arg-bin=audio-daemon=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=audio-daemon=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
