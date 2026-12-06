#include "../src/log.h"
#include "../src/qwen4_ref.h"

#include <cstdio>
#include <cstring>
#include <iostream>

// qwen4_dump ref <model_dir> <logits.f32> <streams.f32>: token ids on stdin; writes the logits and layer streams of every position.
static void write_all(const char *path, const std::vector<float> &v) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(v.data(), 4, v.size(), f) != v.size() || fclose(f) != 0) MINF_FAIL("cannot write %s", path);
}

int main(int argc, char **argv) {
    if (argc != 5 || strcmp(argv[1], "ref") != 0) {
        fprintf(stderr, "usage: qwen4_dump ref <model_dir> <logits.f32> <streams.f32> < ids\n");
        return 2;
    }
    std::vector<int32_t> ids;
    int32_t id;
    while (std::cin >> id) ids.push_back(id);
    if (ids.empty()) MINF_FAIL("empty prompt");
    Qwen4Ref m(argv[2]);
    std::vector<float> logits, streams;
    for (int32_t t : ids) {
        std::vector<float> l = m.forward(t, &streams);
        logits.insert(logits.end(), l.begin(), l.end());
    }
    write_all(argv[3], logits);
    write_all(argv[4], streams);
    return 0;
}
