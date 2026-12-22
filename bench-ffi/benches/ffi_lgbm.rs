//! LightGBM FFI baseline for `BENCHMARKS.md` (wave 6, w6-t3).
//!
//! Links the import library shipped in the python wheel
//! (`site-packages\lightgbm\lib\lib_lightgbm.lib`) and calls the LightGBM C
//! API directly on the SAME committed fixture the Rust criterion benches use
//! (`lightgbm-infer/tests/parity/fixtures/multiclass`, 15 trees, 3 classes,
//! 5 features).
//!
//! Timed region: `LGBM_BoosterPredictForMat` only - model loading and the
//! row-major input matrix are prepared OUTSIDE the timed region and the
//! output buffer is pre-allocated, so the number measures the LightGBM C++
//! core plus minimal C-API call overhead. Input dtype is float64, matching
//! what the python wrapper passes for float64 numpy input (`_c_float_array`
//! in lightgbm/basic.py passes FLOAT64 through without conversion).
//!
//! Runtime requirement: `lib_lightgbm.dll` (shipped at
//! `site-packages\lightgbm\bin\lib_lightgbm.dll`) must be findable at process
//! start; add its directory to PATH before running `cargo bench` here.

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

use bench_ffi::{cycled_rows, fmt_us, read_csv, time_p50};

const SCALE_ROWS: [usize; 5] = [1, 10, 100, 1000, 10000];
const NCOL: usize = 5;
const NCLASS: usize = 3;
const DTYPE_FLOAT64: c_int = 1;
const PREDICT_NORMAL: c_int = 0;

type BoosterHandle = *mut c_void;

#[link(name = "lib_lightgbm")]
extern "C" {
    fn LGBM_BoosterCreateFromModelfile(
        filename: *const c_char,
        out_num_iterations: *mut c_int,
        out: *mut BoosterHandle,
    ) -> c_int;
    fn LGBM_BoosterPredictForMat(
        handle: BoosterHandle,
        data: *const c_void,
        data_type: c_int,
        nrow: i32,
        ncol: i32,
        is_row_major: c_int,
        predict_type: c_int,
        start_iteration: c_int,
        num_iteration: c_int,
        parameter: *const c_char,
        out_len: *mut i64,
        out_result: *mut f64,
    ) -> c_int;
    fn LGBM_BoosterFree(handle: BoosterHandle) -> c_int;
}

fn flat_rows(rows: &[&[f64]]) -> Vec<f64> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn predict(
    handle: BoosterHandle,
    param: *const c_char,
    input: &[f64],
    nrow: usize,
    out: &mut [f64],
) -> usize {
    let mut out_len: i64 = 0;
    let rc = unsafe {
        LGBM_BoosterPredictForMat(
            handle,
            input.as_ptr() as *const c_void,
            DTYPE_FLOAT64,
            nrow as i32,
            NCOL as i32,
            1,
            PREDICT_NORMAL,
            0,
            -1,
            param,
            &mut out_len,
            out.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "LGBM_BoosterPredictForMat failed: {rc}");
    out_len as usize
}

fn main() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("lightgbm-infer")
        .join("tests")
        .join("parity")
        .join("fixtures")
        .join("multiclass");
    // The committed fixture `model.txt` is line-wrapped (long value lists
    // broken across lines), which the LightGBM C API cannot parse; this bench
    // reads the mechanically un-wrapped copy committed next to the python
    // baseline script instead (values identical to the fixture; see the
    // BENCHMARKS.md methodology section).
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("scripts")
        .join("lightgbm_multiclass_model_unwrapped.txt");
    let fixture = read_csv(repo.join("X.csv").to_str().expect("utf8 path"));
    let expected = read_csv(repo.join("expected.csv").to_str().expect("utf8 path"));
    assert!(!fixture.is_empty(), "no fixture rows");
    assert!(
        fixture.iter().all(|r| r.len() == NCOL),
        "unexpected feature count"
    );

    let model_c = CString::new(model.to_str().expect("utf8 path")).unwrap();
    let param = CString::new("").unwrap();
    let mut iters: c_int = 0;
    let mut handle: BoosterHandle = std::ptr::null_mut();
    let rc = unsafe { LGBM_BoosterCreateFromModelfile(model_c.as_ptr(), &mut iters, &mut handle) };
    assert_eq!(rc, 0, "LGBM_BoosterCreateFromModelfile failed: {rc}");
    println!("loaded model.txt: {iters} boosting iterations, {NCOL} features, {NCLASS} classes");

    // Parity check on the full fixture (outside any timed region).
    {
        let all_rows: Vec<&[f64]> = fixture.iter().map(Vec::as_slice).collect();
        let input = flat_rows(&all_rows);
        let mut out = vec![0.0; fixture.len() * NCLASS];
        let written = predict(handle, param.as_ptr(), &input, fixture.len(), &mut out);
        assert_eq!(written, expected.len() * NCLASS, "unexpected output size");
        let mut max_diff = 0.0f64;
        for (a, b) in out.iter().zip(expected.iter().flatten()) {
            max_diff = max_diff.max((a - b).abs());
        }
        println!("parity vs expected.csv: max abs diff = {max_diff:.3e}");
    }

    println!("| lightgbm C-API (LGBM_BoosterPredictForMat) | rows | p50 | per row | reps |");
    for n in SCALE_ROWS {
        let rows = cycled_rows(&fixture, n);
        let input = flat_rows(&rows);
        let mut out = vec![0.0; n * NCLASS];
        let (p50, reps) = time_p50(|| {
            let _ = predict(handle, param.as_ptr(), &input, n, &mut out);
        });
        println!(
            "| multiclass | {n} | {} | {} | {reps} |",
            fmt_us(p50),
            fmt_us(p50 / n as f64)
        );
    }

    unsafe { LGBM_BoosterFree(handle) };
}
