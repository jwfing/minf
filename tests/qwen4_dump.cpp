#include "../src/log.h"
#include "../src/qwen4_gpu.h"
#include "../src/qwen4_ref.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

// qwen4_dump ref|gpu|prefill|steps <model_dir> <logits.f32> <streams.f32> < ids: all positions, or the last after a prefill (-1 splits prefill calls).
static void write_all(const char *path, const std::vector<float> &v) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(v.data(), 4, v.size(), f) != v.size() || fclose(f) != 0) MINF_FAIL("cannot write %s", path);
}

int main(int argc, char **argv) {
    const std::string mode = argc == 5 ? argv[1] : "";
    if (mode != "ref" && mode != "gpu" && mode != "prefill" && mode != "steps") {
        fprintf(stderr, "usage: qwen4_dump ref|gpu|prefill|steps <model_dir> <logits.f32> <streams.f32> < ids\n");
        return 2;
    }
    std::vector<int32_t> ids;
    int32_t id;
    while (std::cin >> id) ids.push_back(id);
    if (ids.empty()) MINF_FAIL("empty prompt");
    std::vector<float> logits, streams;
    if (mode == "prefill" || mode == "steps") {
        Qwen4Gpu m(argv[2], 2048);
        size_t start = 0;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            if (ids[i] >= 0 && mode == "steps") m.forward(ids[i]);
            if (ids[i] >= 0 || mode != "prefill") continue;
            m.prefill(ids.data() + start, (uint32_t)(i - start));
            start = i + 1;
        }
        if (mode == "prefill") m.prefill(ids.data() + start, (uint32_t)(ids.size() - 1 - start));
        const float *l = m.forward(ids.back(), &streams);
        logits.assign(l, l + m.cfg.vocab);
    } else if (mode == "gpu") {
        Qwen4Gpu m(argv[2], 2048);
        for (int32_t t : ids) {
            const float *l = m.forward(t, &streams);
            logits.insert(logits.end(), l, l + m.cfg.vocab);
        }
    } else {
        Qwen4Ref m(argv[2]);
        for (int32_t t : ids) {
            std::vector<float> l = m.forward(t, &streams);
            logits.insert(logits.end(), l.begin(), l.end());
        }
    }
    write_all(argv[3], logits);
    write_all(argv[4], streams);
    return 0;
}
