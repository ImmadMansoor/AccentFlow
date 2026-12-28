fn main() {
    #[cfg(target_os = "windows")]
    {
        let icon = "../../src-tauri/icons/icon.ico";
        println!("cargo:rerun-if-changed={icon}");
        tauri_winres::WindowsResource::new()
            .set_icon_with_id(icon, "101")
            .compile_for(&["audio-daemon"])
            .expect("embed AccentFlow tray icon");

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
