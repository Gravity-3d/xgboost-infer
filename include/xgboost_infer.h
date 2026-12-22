#ifndef XGBOOST_INFER_H
#define XGBOOST_INFER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XGBI_STATUS_OK 0
#define XGBI_STATUS_INVALID_MODEL 1
#define XGBI_STATUS_INVALID_INPUT 2
#define XGBI_STATUS_IO 3
#define XGBI_STATUS_NULL_ARG 4
#define XGBI_STATUS_PANIC 5

/* Opaque C name; the exported ABI uses void * handles. */
typedef struct xgbi_model xgbi_model;

/**
 * Load a model from a NUL-terminated UTF-8 JSON string.
 *
 * `json` must point to a valid, immutable, NUL-terminated string, and
 * `out_handle` must point to writable storage for a model handle. On success,
 * ownership of the handle passes to the caller; on failure, the output handle
 * is set to NULL. A NULL `out_handle` or `json` returns XGBI_STATUS_NULL_ARG;
 * invalid UTF-8 returns XGBI_STATUS_INVALID_MODEL.
 */
int xgbi_load_model_from_json(const char* json, void** out_handle);

/**
 * Load a model from a NUL-terminated UTF-8 file path.
 *
 * `path` must point to a valid, immutable, NUL-terminated string, and
 * `out_handle` must point to writable storage for a model handle. On success,
 * ownership of the handle passes to the caller; on failure, the output handle
 * is set to NULL. A NULL `out_handle` or `path` returns XGBI_STATUS_NULL_ARG;
 * invalid UTF-8 returns XGBI_STATUS_INVALID_INPUT.
 */
int xgbi_load_model_from_file(const char* path, void** out_handle);

/**
 * Free a model handle returned by one of the load functions.
 *
 * A non-NULL `handle` must be a live handle returned by
 * `xgbi_load_model_from_json` or `xgbi_load_model_from_file`, and must not
 * already have been freed. NULL is a no-op returning XGBI_STATUS_OK. After a
 * successful free, the handle must not be used.
 */
int xgbi_free_model(void* handle);

/**
 * Predict one row into a caller-provided output buffer.
 *
 * `handle` must be a live model handle and must not be freed concurrently.
 * `features` must point to `n_features` readable double values, and `out` must
 * point to writable storage with capacity `out_cap`. If `out_len` is non-NULL,
 * it must point to writable storage for a size_t. Input and output buffers
 * must not overlap. NULL `handle`, `features`, or `out` returns
 * XGBI_STATUS_NULL_ARG; on success, `out_len` receives the output count when
 * non-NULL.
 */
int xgbi_predict_row(void* handle, const double* features, size_t n_features,
                     double* out, size_t out_cap, size_t* out_len);

/**
 * Return the number of input features expected by a model handle.
 *
 * A non-NULL `handle` must be a live handle returned by a loader and must not
 * be freed concurrently. Returns zero and records an error when `handle` is
 * NULL or a panic occurs. Model handles may be used from any thread;
 * `xgbi_last_error` storage is specific to the calling thread.
 */
size_t xgbi_num_features(void* handle);

/**
 * Return the number of outputs produced by a model handle.
 *
 * Regression and binary objectives produce one output; `multi:softprob`
 * produces `num_classes` outputs. A non-NULL `handle` must be a live handle
 * returned by a loader and must not be freed concurrently. NULL or panic
 * returns zero and records an error. Model handles may be used from any
 * thread; `xgbi_last_error` storage is specific to the calling thread.
 */
size_t xgbi_num_outputs(void* handle);

/**
 * Return the calling thread's most recent FFI error message.
 *
 * The returned pointer is never NULL. It is initially an empty string and
 * remains valid until the next call on this thread. The caller must not free
 * or mutate the returned string. The storage is thread-local; model handles
 * themselves may be used from any thread.
 */
const char* xgbi_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* XGBOOST_INFER_H */
