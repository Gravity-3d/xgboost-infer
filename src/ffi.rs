//! C ABI shim for model loading, inference, and error reporting.
//!
//! `Model` is Send + Sync plain data. Handles own a [`Model`] and may be used
//! from any thread while they remain valid. Error messages are stored per
//! thread for `xgbi_last_error`.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use crate::{Error, Model, Predictor};

/// Success status.
pub const XGBI_STATUS_OK: i32 = 0;
/// The model is malformed or unsupported.
pub const XGBI_STATUS_INVALID_MODEL: i32 = 1;
/// The supplied input has an invalid shape or encoding.
pub const XGBI_STATUS_INVALID_INPUT: i32 = 2;
/// An I/O operation failed.
pub const XGBI_STATUS_IO: i32 = 3;
/// A required argument was NULL.
pub const XGBI_STATUS_NULL_ARG: i32 = 4;
/// A panic was caught at the FFI boundary.
pub const XGBI_STATUS_PANIC: i32 = 5;

const PANIC_MESSAGE: &str = "panic caught in FFI entry point";
static EMPTY_ERROR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> =
        RefCell::new(CString::new("").expect("empty C string"));
}

struct FfiError {
    status: i32,
    message: String,
}

impl FfiError {
    fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn from_error(error: Error) -> Self {
        let status = match &error {
            Error::InvalidModel(_) => XGBI_STATUS_INVALID_MODEL,
            Error::InvalidInput(_) => XGBI_STATUS_INVALID_INPUT,
            Error::Io(_) => XGBI_STATUS_IO,
        };
        Self::new(status, error.to_string())
    }
}

fn empty_error_ptr() -> *const c_char {
    EMPTY_ERROR.as_ptr().cast()
}

fn set_last_error(message: &str) {
    // `try_with` and `try_borrow_mut` keep error reporting from introducing a
    // new panic while handling an earlier failure.
    let _ = LAST_ERROR.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return;
        };
        let sanitized = message.replace('\0', "\\0");
        let replacement = CString::new(sanitized)
            .unwrap_or_else(|_| CString::new("FFI error").expect("static C string"));
        *slot = replacement;
    });
}

fn current_last_error() -> *const c_char {
    match LAST_ERROR.try_with(|cell| {
        cell.try_borrow()
            .map(|message| message.as_ptr())
            .unwrap_or_else(|_| empty_error_ptr())
    }) {
        Ok(pointer) => pointer,
        Err(_) => empty_error_ptr(),
    }
}

fn run_status<F>(body: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => XGBI_STATUS_OK,
        Ok(Err(error)) => {
            set_last_error(&error.message);
            error.status
        }
        Err(_) => {
            set_last_error(PANIC_MESSAGE);
            XGBI_STATUS_PANIC
        }
    }
}

fn run_usize<F>(body: F) -> usize
where
    F: FnOnce() -> Result<usize, FfiError>,
{
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            set_last_error(&error.message);
            0
        }
        Err(_) => {
            set_last_error(PANIC_MESSAGE);
            0
        }
    }
}

fn output_count(model: &Model) -> usize {
    if model.objective() == "multi:softprob" {
        model.num_classes()
    } else {
        1
    }
}

/// Load a model from a NUL-terminated UTF-8 JSON string.
///
/// # Safety
/// C-ABI contract: `json` must point to a valid, immutable, NUL-terminated
/// string, and `out_handle` must point to writable storage for a model handle.
/// On success, ownership of the handle passes to the caller; on failure, the
/// output handle is set to NULL.
#[no_mangle]
pub unsafe extern "C" fn xgbi_load_model_from_json(
    json: *const c_char,
    out_handle: *mut *mut c_void,
) -> i32 {
    run_status(|| {
        if out_handle.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "out_handle must not be NULL",
            ));
        }

        // SAFETY: `out_handle` is non-NULL; the caller guarantees writable
        // storage for the output handle.
        unsafe { *out_handle = ptr::null_mut() };

        if json.is_null() {
            return Err(FfiError::new(XGBI_STATUS_NULL_ARG, "json must not be NULL"));
        }

        // SAFETY: the C caller guarantees a valid NUL-terminated `json` string
        // that remains immutable for the duration of this call.
        let json = unsafe { CStr::from_ptr(json) }.to_str().map_err(|_| {
            FfiError::new(XGBI_STATUS_INVALID_MODEL, "model JSON is not valid UTF-8")
        })?;
        let model = Model::from_json(json).map_err(FfiError::from_error)?;
        let handle = Box::into_raw(Box::new(model));

        // SAFETY: `out_handle` is non-NULL and writable. Ownership of `handle`
        // is transferred to the caller only after this successful write.
        unsafe { *out_handle = handle.cast() };
        Ok(())
    })
}

/// Load a model from a NUL-terminated UTF-8 file path.
///
/// # Safety
/// C-ABI contract: `path` must point to a valid, immutable, NUL-terminated
/// string, and `out_handle` must point to writable storage for a model handle.
/// On success, ownership of the handle passes to the caller; on failure, the
/// output handle is set to NULL.
#[no_mangle]
pub unsafe extern "C" fn xgbi_load_model_from_file(
    path: *const c_char,
    out_handle: *mut *mut c_void,
) -> i32 {
    run_status(|| {
        if out_handle.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "out_handle must not be NULL",
            ));
        }

        // SAFETY: `out_handle` is non-NULL; the caller guarantees writable
        // storage for the output handle.
        unsafe { *out_handle = ptr::null_mut() };

        if path.is_null() {
            return Err(FfiError::new(XGBI_STATUS_NULL_ARG, "path must not be NULL"));
        }

        // SAFETY: the C caller guarantees a valid NUL-terminated `path` string
        // that remains immutable for the duration of this call.
        let path = unsafe { CStr::from_ptr(path) }.to_str().map_err(|_| {
            FfiError::new(XGBI_STATUS_INVALID_INPUT, "model path is not valid UTF-8")
        })?;
        let model = Model::from_file(path).map_err(FfiError::from_error)?;
        let handle = Box::into_raw(Box::new(model));

        // SAFETY: `out_handle` is non-NULL and writable. Ownership of `handle`
        // is transferred to the caller only after this successful write.
        unsafe { *out_handle = handle.cast() };
        Ok(())
    })
}

/// Free a model handle returned by one of the load functions.
///
/// # Safety
/// C-ABI contract: a non-NULL `handle` must be a live handle returned by
/// `xgbi_load_model_from_json` or `xgbi_load_model_from_file`, and must not
/// already have been freed. `NULL` is a no-op returning `XGBI_STATUS_OK`.
#[no_mangle]
pub unsafe extern "C" fn xgbi_free_model(handle: *mut c_void) -> i32 {
    run_status(|| {
        if handle.is_null() {
            return Ok(());
        }

        // SAFETY: the C caller guarantees that `handle` is a live handle
        // returned by a loader and has not been freed previously.
        unsafe { drop(Box::from_raw(handle.cast::<Model>())) };
        Ok(())
    })
}

/// Predict one row into a caller-provided output buffer.
///
/// # Safety
/// C-ABI contract: `handle` must be a live model handle and must not be freed
/// concurrently. `features` must point to `n_features` readable `f64` values,
/// and `out` must point to writable storage with capacity `out_cap`. If
/// `out_len` is non-NULL, it must point to writable storage for a `usize`.
/// Input and output buffers must not overlap.
#[no_mangle]
pub unsafe extern "C" fn xgbi_predict_row(
    handle: *mut c_void,
    features: *const f64,
    n_features: usize,
    out: *mut f64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    run_status(|| {
        if handle.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "handle must not be NULL",
            ));
        }
        if features.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "features must not be NULL",
            ));
        }
        if out.is_null() {
            return Err(FfiError::new(XGBI_STATUS_NULL_ARG, "out must not be NULL"));
        }

        // SAFETY: the C caller guarantees that `handle` is a live model handle
        // and remains valid for this call.
        let model = unsafe { &*handle.cast::<Model>() };
        let multi = model.objective() == "multi:softprob";
        let num_outputs = output_count(model);

        if n_features != model.num_features() {
            return Err(FfiError::new(
                XGBI_STATUS_INVALID_INPUT,
                "feature count mismatch",
            ));
        }
        if out_cap < num_outputs {
            return Err(FfiError::new(
                XGBI_STATUS_INVALID_INPUT,
                format!("output buffer too small: got {out_cap}, expected at least {num_outputs}"),
            ));
        }

        // SAFETY: the feature count was validated against the model, and the
        // caller guarantees that `features` is readable for that many values.
        let row = unsafe { std::slice::from_raw_parts(features, n_features) };
        let predictor = Predictor::new(model);

        if multi {
            let values = predictor
                .predict_one_multi(row)
                .map_err(FfiError::from_error)?;
            if values.len() != num_outputs {
                return Err(FfiError::new(
                    XGBI_STATUS_INVALID_INPUT,
                    "prediction returned an unexpected output count",
                ));
            }

            // SAFETY: `out_cap` was validated against `num_outputs`, and the
            // caller guarantees writable output storage of that capacity.
            let destination = unsafe { std::slice::from_raw_parts_mut(out, values.len()) };
            destination.copy_from_slice(&values);
            if !out_len.is_null() {
                // SAFETY: the caller guarantees writable `out_len` storage when
                // the optional pointer is non-NULL.
                unsafe { *out_len = values.len() };
            }
        } else {
            let value = predictor.predict_one(row).map_err(FfiError::from_error)?;

            // SAFETY: scalar objectives have one output, and `out` was checked
            // for NULL and validated against that capacity.
            unsafe { *out = value };
            if !out_len.is_null() {
                // SAFETY: the caller guarantees writable `out_len` storage when
                // the optional pointer is non-NULL.
                unsafe { *out_len = 1 };
            }
        }
        Ok(())
    })
}

/// Return the number of input features expected by a model handle.
///
/// Returns zero and records an error when `handle` is NULL or a panic occurs.
///
/// # Safety
/// C-ABI contract: a non-NULL `handle` must be a live handle returned by a
/// loader and must not be freed concurrently. Model handles may be used from
/// any thread; `xgbi_last_error` storage is specific to the calling thread.
#[no_mangle]
pub unsafe extern "C" fn xgbi_num_features(handle: *mut c_void) -> usize {
    run_usize(|| {
        if handle.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "handle must not be NULL",
            ));
        }

        // SAFETY: the C caller guarantees that `handle` is a live model handle.
        Ok(unsafe { &*handle.cast::<Model>() }.num_features())
    })
}

/// Return the number of outputs produced by a model handle.
///
/// Regression and binary objectives produce one output; `multi:softprob`
/// produces `num_classes` outputs. NULL or panic returns zero and records an
/// error.
///
/// # Safety
/// C-ABI contract: a non-NULL `handle` must be a live handle returned by a
/// loader and must not be freed concurrently. Model handles may be used from
/// any thread; `xgbi_last_error` storage is specific to the calling thread.
#[no_mangle]
pub unsafe extern "C" fn xgbi_num_outputs(handle: *mut c_void) -> usize {
    run_usize(|| {
        if handle.is_null() {
            return Err(FfiError::new(
                XGBI_STATUS_NULL_ARG,
                "handle must not be NULL",
            ));
        }

        // SAFETY: the C caller guarantees that `handle` is a live model handle.
        Ok(output_count(unsafe { &*handle.cast::<Model>() }))
    })
}

/// Return the calling thread's most recent FFI error message.
///
/// The returned pointer is never NULL. It is initially an empty string and
/// remains valid until the next call on this thread.
///
/// # Safety
/// C-ABI contract: the caller must not free or mutate the returned string.
/// The storage is thread-local; model handles themselves may be used from any
/// thread.
#[no_mangle]
pub unsafe extern "C" fn xgbi_last_error() -> *const c_char {
    match catch_unwind(AssertUnwindSafe(current_last_error)) {
        Ok(pointer) if !pointer.is_null() => pointer,
        _ => empty_error_ptr(),
    }
}
