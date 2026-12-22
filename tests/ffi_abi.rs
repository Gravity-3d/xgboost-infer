//! C ABI tests for the `ffi` module.
//!
//! These exercise the extern "C" surface exactly as a C caller would:
//! load / predict / free, error codes, NULL handling, and `xgbi_last_error`.

use std::ffi::{c_void, CStr, CString};
use std::fs;
use std::ptr;
use xgboost_infer::ffi;

fn fixture(case: &str, file: &str) -> String {
    fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/parity/fixtures")
            .join(case)
            .join(file),
    )
    .unwrap()
}

fn load(case: &str) -> *mut c_void {
    let json = fixture(case, "model.json");
    let cjson = CString::new(json).unwrap();
    let mut handle: *mut c_void = ptr::null_mut();
    let st = unsafe { ffi::xgbi_load_model_from_json(cjson.as_ptr(), &mut handle) };
    assert_eq!(st, ffi::XGBI_STATUS_OK, "load {case} failed");
    assert!(!handle.is_null());
    handle
}

fn rows(case: &str) -> Vec<Vec<f64>> {
    fixture(case, "X.csv")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|v| v.parse::<f64>().unwrap()).collect())
        .collect()
}

fn expected(case: &str) -> Vec<Vec<f64>> {
    fixture(case, "expected.csv")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|v| v.parse::<f64>().unwrap()).collect())
        .collect()
}

#[test]
fn abi_binary_model_roundtrip() {
    let handle = load("binary_d4");
    let xs = rows("binary_d4");
    let exps = expected("binary_d4");
    let mut out = [0.0f64; 1];
    let mut out_len = 0usize;
    for (row, exp) in xs.iter().zip(exps.iter()) {
        let st = unsafe {
            ffi::xgbi_predict_row(
                handle,
                row.as_ptr(),
                row.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            )
        };
        assert_eq!(st, ffi::XGBI_STATUS_OK);
        assert_eq!(out_len, 1);
        assert!(
            (out[0] - exp[0]).abs() <= 1e-6,
            "got {} want {}",
            out[0],
            exp[0]
        );
    }
    unsafe { ffi::xgbi_free_model(handle) };
}

#[test]
fn abi_softprob_three_outputs() {
    let handle = load("softprob_d3");
    let xs = rows("softprob_d3");
    let exps = expected("softprob_d3");
    assert_eq!(unsafe { ffi::xgbi_num_outputs(handle) }, 3);
    let mut out = [0.0f64; 3];
    let mut out_len = 0usize;
    for (row, exp) in xs.iter().zip(exps.iter()) {
        let st = unsafe {
            ffi::xgbi_predict_row(
                handle,
                row.as_ptr(),
                row.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            )
        };
        assert_eq!(st, ffi::XGBI_STATUS_OK);
        assert_eq!(out_len, 3);
        for (a, b) in out.iter().zip(exp.iter()) {
            assert!((a - b).abs() <= 1e-6);
        }
    }
    unsafe { ffi::xgbi_free_model(handle) };
}

#[test]
fn abi_reg_margin() {
    let handle = load("reg_d3");
    let xs = rows("reg_d3");
    let exps = expected("reg_d3");
    let mut out = [0.0f64; 1];
    let mut out_len = 0usize;
    for (row, exp) in xs.iter().zip(exps.iter()) {
        let st = unsafe {
            ffi::xgbi_predict_row(
                handle,
                row.as_ptr(),
                row.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            )
        };
        assert_eq!(st, ffi::XGBI_STATUS_OK);
        assert!((out[0] - exp[0]).abs() <= 1e-6);
    }
    unsafe { ffi::xgbi_free_model(handle) };
}

#[test]
fn abi_error_paths() {
    // invalid model JSON
    let bad = CString::new("{ not valid json").unwrap();
    let mut handle: *mut c_void = ptr::null_mut();
    let st = unsafe { ffi::xgbi_load_model_from_json(bad.as_ptr(), &mut handle) };
    assert_eq!(st, ffi::XGBI_STATUS_INVALID_MODEL);
    assert!(handle.is_null());
    let err = unsafe { CStr::from_ptr(ffi::xgbi_last_error()) };
    assert!(
        !err.to_bytes().is_empty(),
        "last_error must be set after failure"
    );

    // NULL json pointer
    let st = unsafe { ffi::xgbi_load_model_from_json(ptr::null(), &mut handle) };
    assert_eq!(st, ffi::XGBI_STATUS_NULL_ARG);

    // load from file
    let path = CString::new(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/parity/fixtures/binary_d4/model.json")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let st = unsafe { ffi::xgbi_load_model_from_file(path.as_ptr(), &mut handle) };
    assert_eq!(st, ffi::XGBI_STATUS_OK);

    // wrong feature count
    let short = [0.5f64, 0.25];
    let mut out = [0.0f64; 1];
    let mut out_len = 0usize;
    let st = unsafe {
        ffi::xgbi_predict_row(
            handle,
            short.as_ptr(),
            short.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    assert_eq!(st, ffi::XGBI_STATUS_INVALID_INPUT);

    // out buffer too small (softprob model with 1-slot buffer)
    let sp = load("softprob_d3");
    let row8 = [0.0f64; 8];
    let st = unsafe {
        ffi::xgbi_predict_row(
            sp,
            row8.as_ptr(),
            row8.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    assert_eq!(st, ffi::XGBI_STATUS_INVALID_INPUT);
    unsafe { ffi::xgbi_free_model(sp) };

    // predict with NULL handle / NULL features
    let st = unsafe {
        ffi::xgbi_predict_row(
            ptr::null_mut(),
            row8.as_ptr(),
            row8.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    assert_eq!(st, ffi::XGBI_STATUS_NULL_ARG);

    // free(NULL) is a no-op returning OK
    assert_eq!(
        unsafe { ffi::xgbi_free_model(ptr::null_mut()) },
        ffi::XGBI_STATUS_OK
    );

    unsafe { ffi::xgbi_free_model(handle) };
}
