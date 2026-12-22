//! Link setup for the LightGBM FFI bench: point the MSVC linker at the
//! import library shipped in the python wheel (no vendored binaries, no
//! third-party crates). The runtime DLL (`lib_lightgbm.dll`, shipped at
//! `site-packages\lightgbm\bin`) must be on PATH at process start.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-link-search=native={}",
        r"C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\Lib\site-packages\lightgbm\lib"
    );
}
