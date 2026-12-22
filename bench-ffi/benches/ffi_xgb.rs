//! XGBoost FFI baseline for `BENCHMARKS.md` (wave 6, w6-t3).
//!
//! The xgboost python wheel ships only `xgboost\lib\xgboost.dll` - no import
//! library - so instead of generating one with MSVC tooling this bench
//! resolves the C API at RUNTIME via `LoadLibraryA`/`GetProcAddress`
//! (kernel32 only; no third-party crates). It calls the same committed
//! fixtures the Rust criterion benches use (root
//! `tests/parity/fixtures/softprob_d3` and `binary_d4`).
//!
//! Timed region: `XGBoosterPredict` only - booster loading and DMatrix
//! construction happen OUTSIDE the timed region, and the output pointer is
//! returned into a caller-provided variable, so the number measures the
//! xgboost C++ core plus minimal C-API call overhead. This mirrors the python
//! baseline, where `booster.predict(DMatrix)` also excludes DMatrix
//! construction. DMatrix data is float32 (the internal DMatrix precision,
//! same as the python wrapper's conversion of float64 numpy input).

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;

use bench_ffi::{cycled_rows, fmt_us, read_csv, time_p50};

const SCALE_ROWS: [usize; 5] = [1, 10, 100, 1000, 10000];

type BoosterHandle = *mut c_void;
type DMatrixHandle = *mut c_void;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

unsafe fn lookup(module: *mut c_void, name: &str) -> *mut c_void {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(module, c.as_ptr());
    assert!(!p.is_null(), "symbol not found in xgboost.dll: {name}");
    p
}

unsafe fn get_ffi<F>(module: *mut c_void, name: &str) -> F {
    let p = lookup(module, name);
    assert_eq!(
        std::mem::size_of::<F>(),
        std::mem::size_of::<*mut c_void>(),
        "unexpected function pointer size for {name}"
    );
    std::mem::transmute_copy::<*mut c_void, F>(&p)
}

type XGBoosterCreateFn =
    unsafe extern "C" fn(*const *const c_char, u64, *mut BoosterHandle) -> c_int;
type XGBoosterLoadModelFn = unsafe extern "C" fn(BoosterHandle, *const c_char) -> c_int;
type XGDMatrixCreateFromMatFn =
    unsafe extern "C" fn(*const f32, u64, u64, f32, *mut DMatrixHandle) -> c_int;
type XGBoosterPredictFn = unsafe extern "C" fn(
    BoosterHandle,
    DMatrixHandle,
    c_int,
    c_uint,
    c_int,
    *mut u64,
    *mut *const f32,
) -> c_int;
type XGDMatrixFreeFn = unsafe extern "C" fn(DMatrixHandle);
type XGBoosterFreeFn = unsafe extern "C" fn(BoosterHandle);

struct Api {
    create: XGBoosterCreateFn,
    load: XGBoosterLoadModelFn,
    dmat_create: XGDMatrixCreateFromMatFn,
    predict: XGBoosterPredictFn,
    dmat_free: XGDMatrixFreeFn,
    booster_free: XGBoosterFreeFn,
}

fn flat_f32(rows: &[&[f64]]) -> Vec<f32> {
    rows.iter()
        .flat_map(|r| r.iter().map(|v| *v as f32))
        .collect()
}

fn run_case(api: &Api, label: &str, case: &Path, nclass: usize) {
    let fixture = read_csv(case.join("X.csv").to_str().expect("utf8 path"));
    let expected = read_csv(case.join("expected.csv").to_str().expect("utf8 path"));
    assert!(!fixture.is_empty(), "no fixture rows");

    let model_c = CString::new(case.join("model.json").to_str().expect("utf8 path")).unwrap();
    let mut handle: BoosterHandle = std::ptr::null_mut();
    let rc = unsafe { (api.create)(std::ptr::null(), 0, &mut handle) };
    assert_eq!(rc, 0, "XGBoosterCreate failed: {rc}");
    let rc = unsafe { (api.load)(handle, model_c.as_ptr()) };
    assert_eq!(rc, 0, "XGBoosterLoadModel failed: {rc}");
    println!("loaded {label}: model.json ({} features)", fixture[0].len());

    // Parity check on the full fixture (outside any timed region).
    {
        let all_rows: Vec<&[f64]> = fixture.iter().map(Vec::as_slice).collect();
        let input = flat_f32(&all_rows);
        let mut dmat: DMatrixHandle = std::ptr::null_mut();
        let rc = unsafe {
            (api.dmat_create)(
                input.as_ptr(),
                fixture.len() as u64,
                fixture[0].len() as u64,
                f32::NAN,
                &mut dmat,
            )
        };
        assert_eq!(rc, 0, "XGDMatrixCreateFromMat failed: {rc}");
        let mut out_len: u64 = 0;
        let mut out_ptr: *const f32 = std::ptr::null();
        let rc = unsafe { (api.predict)(handle, dmat, 0, 0, 0, &mut out_len, &mut out_ptr) };
        assert_eq!(rc, 0, "XGBoosterPredict failed: {rc}");
        let out = unsafe { std::slice::from_raw_parts(out_ptr, out_len as usize) };
        assert_eq!(out.len(), expected.len() * nclass, "unexpected output size");
        let mut max_diff = 0.0f64;
        for (a, b) in out.iter().zip(expected.iter().flatten()) {
            max_diff = max_diff.max((*a as f64 - b).abs());
        }
        println!("{label} parity vs expected.csv: max abs diff = {max_diff:.3e}");
        unsafe { (api.dmat_free)(dmat) };
    }

    for n in SCALE_ROWS {
        let rows = cycled_rows(&fixture, n);
        let input = flat_f32(&rows);
        let mut dmat: DMatrixHandle = std::ptr::null_mut();
        let rc = unsafe {
            (api.dmat_create)(
                input.as_ptr(),
                n as u64,
                rows[0].len() as u64,
                f32::NAN,
                &mut dmat,
            )
        };
        assert_eq!(rc, 0, "XGDMatrixCreateFromMat failed: {rc}");
        let (p50, reps) = time_p50(|| {
            let mut out_len: u64 = 0;
            let mut out_ptr: *const f32 = std::ptr::null();
            let rc = unsafe { (api.predict)(handle, dmat, 0, 0, 0, &mut out_len, &mut out_ptr) };
            assert_eq!(rc, 0, "XGBoosterPredict failed: {rc}");
            std::hint::black_box(out_len);
        });
        unsafe { (api.dmat_free)(dmat) };
        println!(
            "| {label} | {n} | {} | {} | {reps} |",
            fmt_us(p50),
            fmt_us(p50 / n as f64)
        );
    }

    unsafe { (api.booster_free)(handle) };
}

fn main() {
    let dll = r"C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\Lib\site-packages\xgboost\lib\xgboost.dll";
    let dll_c = CString::new(dll).unwrap();
    let module = unsafe { LoadLibraryA(dll_c.as_ptr()) };
    if module.is_null() {
        println!("SKIPPED: could not load {dll} (LoadLibraryA failed)");
        return;
    }
    println!("loaded xgboost.dll via LoadLibraryA");
    let api = Api {
        create: unsafe { get_ffi(module, "XGBoosterCreate") },
        load: unsafe { get_ffi(module, "XGBoosterLoadModel") },
        dmat_create: unsafe { get_ffi(module, "XGDMatrixCreateFromMat") },
        predict: unsafe { get_ffi(module, "XGBoosterPredict") },
        dmat_free: unsafe { get_ffi(module, "XGDMatrixFree") },
        booster_free: unsafe { get_ffi(module, "XGBoosterFree") },
    };

    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tests")
        .join("parity")
        .join("fixtures");
    run_case(&api, "softprob_d3", &repo.join("softprob_d3"), 3);
    run_case(&api, "binary_d4", &repo.join("binary_d4"), 1);
}
