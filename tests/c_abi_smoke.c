#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "xgboost_infer.h"

#define MAX_MODEL_BYTES (1024L * 1024L)

static char *read_model_json(const char *path)
{
    FILE *file = fopen(path, "rb");
    char *buffer = NULL;
    long file_size;
    size_t size;
    size_t bytes_read;

    if (file == NULL) {
        fprintf(stderr, "failed to open model JSON '%s'\n", path);
        return NULL;
    }
    if (fseek(file, 0L, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek model JSON '%s'\n", path);
        fclose(file);
        return NULL;
    }
    file_size = ftell(file);
    if (file_size < 0L) {
        fprintf(stderr, "failed to determine size of model JSON '%s'\n", path);
        fclose(file);
        return NULL;
    }
    if (file_size > MAX_MODEL_BYTES) {
        fprintf(stderr, "model JSON '%s' exceeds 1 MiB\n", path);
        fclose(file);
        return NULL;
    }
    if (fseek(file, 0L, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind model JSON '%s'\n", path);
        fclose(file);
        return NULL;
    }

    size = (size_t)file_size;
    buffer = malloc(size + 1u);
    if (buffer == NULL) {
        fprintf(stderr, "failed to allocate model JSON buffer for '%s'\n", path);
        fclose(file);
        return NULL;
    }
    bytes_read = fread(buffer, 1u, size, file);
    if (bytes_read != size) {
        fprintf(stderr, "failed to read model JSON '%s'\n", path);
        free(buffer);
        fclose(file);
        return NULL;
    }
    if (fclose(file) != 0) {
        fprintf(stderr, "failed to close model JSON '%s'\n", path);
        free(buffer);
        return NULL;
    }

    buffer[bytes_read] = '\0';
    return buffer;
}

int main(int argc, char **argv)
{
    /*
     * X.csv row 1 contains NaNs, as do rows 2 and 3. Row 4 is the first
     * all-numeric data row, so use that row and expected.csv row 4.
     */
    static const double features[] = {
        -0.23319337353226996,
        -1.1595980817585358,
        -0.002622950426346554,
        -1.0674467773768388,
        -0.7505898453427193,
        -0.004907535405237077,
        -0.0315886162012763,
        0.3089041351511771
    };
    static const double expected = 0.19296374917030334;
    const size_t feature_count = sizeof(features) / sizeof(features[0]);
    char *json;
    void *model = NULL;
    double out[1] = {0.0};
    size_t out_len = 0;
    size_t num_features;
    size_t num_outputs;
    int status;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <model.json>\n", argv[0]);
        return 1;
    }

    json = read_model_json(argv[1]);
    if (json == NULL) {
        return 1;
    }
    status = xgbi_load_model_from_json(json, &model);
    free(json);
    if (status != XGBI_STATUS_OK) {
        fprintf(stderr, "xgbi_load_model_from_json failed: %s\n",
                xgbi_last_error());
        return 1;
    }

    num_features = xgbi_num_features(model);
    num_outputs = xgbi_num_outputs(model);
    printf("num_features=%zu\n", num_features);
    printf("num_outputs=%zu\n", num_outputs);
    if (num_features != feature_count || num_outputs != (size_t)1) {
        fprintf(stderr, "unexpected model shape: features=%zu outputs=%zu\n",
                num_features, num_outputs);
        (void)xgbi_free_model(model);
        return 1;
    }

    status = xgbi_predict_row(model, features, feature_count, out,
                              sizeof(out) / sizeof(out[0]), &out_len);
    if (status != XGBI_STATUS_OK) {
        fprintf(stderr, "xgbi_predict_row failed: %s\n", xgbi_last_error());
        (void)xgbi_free_model(model);
        return 1;
    }
    if (out_len != (size_t)1) {
        fprintf(stderr, "unexpected prediction output count: %zu\n", out_len);
        (void)xgbi_free_model(model);
        return 1;
    }
    if (!(fabs(out[0] - expected) <= 1e-6)) {
        fprintf(stderr, "prediction mismatch: got %.17g, expected %.17g\n",
                out[0], expected);
        (void)xgbi_free_model(model);
        return 1;
    }

    status = xgbi_free_model(model);
    if (status != XGBI_STATUS_OK) {
        fprintf(stderr, "xgbi_free_model failed: %s\n", xgbi_last_error());
        return 1;
    }
    printf("C ABI smoke: PASS (pred=%.17g)\n", out[0]);
    return 0;
}
