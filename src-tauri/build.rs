fn main() {
    // Rebuild the Windows executable resource when only the artwork changes.
    println!("cargo:rerun-if-changed=icons/icon.ico");
    tauri_build::build()
}
