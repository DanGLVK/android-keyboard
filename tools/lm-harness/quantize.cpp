// Quantizes a keyboard LM GGUF with the in-tree llama.cpp quantizer.
//
// The app ships llama/ggml from native/jni/src/ggml, so using the same code here
// guarantees the output is readable by the runtime. Quantizing from an F16/F32
// model gives the intended result; requantizing an already-quantized file
// compounds the error, which is why --allow-requantize has to be passed
// explicitly.

#include <cstdio>
#include <cstring>
#include <string>

#include "ggml/llama.h"

namespace {

struct Options {
    std::string modelPath;
    std::string outPath;
    std::string ftype;
    int threads = 4;
    bool allowRequantize = false;
};

void usage() {
    std::fprintf(stderr,
            "usage: lm-quantize --model <in.gguf> --out <out.gguf> --ftype <type>\n"
            "                   [--threads 4] [--allow-requantize]\n"
            "types: q8_0 q6_k q5_k_m q5_k_s q5_0 q5_1 q4_k_m q4_k_s q4_0 q4_1\n");
}

bool parseFtype(const std::string &name, llama_ftype &ftype) {
    if (name == "q8_0") {
        ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    } else if (name == "q6_k") {
        ftype = LLAMA_FTYPE_MOSTLY_Q6_K;
    } else if (name == "q5_k_m") {
        ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;
    } else if (name == "q5_k_s") {
        ftype = LLAMA_FTYPE_MOSTLY_Q5_K_S;
    } else if (name == "q5_0") {
        ftype = LLAMA_FTYPE_MOSTLY_Q5_0;
    } else if (name == "q5_1") {
        ftype = LLAMA_FTYPE_MOSTLY_Q5_1;
    } else if (name == "q4_k_m") {
        ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    } else if (name == "q4_k_s") {
        ftype = LLAMA_FTYPE_MOSTLY_Q4_K_S;
    } else if (name == "q4_0") {
        ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
    } else if (name == "q4_1") {
        ftype = LLAMA_FTYPE_MOSTLY_Q4_1;
    } else {
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    Options opts;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto next = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--model") {
            const char *v = next("--model");
            if (v == nullptr) return 1;
            opts.modelPath = v;
        } else if (arg == "--out") {
            const char *v = next("--out");
            if (v == nullptr) return 1;
            opts.outPath = v;
        } else if (arg == "--ftype") {
            const char *v = next("--ftype");
            if (v == nullptr) return 1;
            opts.ftype = v;
        } else if (arg == "--threads") {
            const char *v = next("--threads");
            if (v == nullptr) return 1;
            opts.threads = std::atoi(v);
        } else if (arg == "--allow-requantize") {
            opts.allowRequantize = true;
        } else if (arg == "-h" || arg == "--help") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            usage();
            return 1;
        }
    }

    if (opts.modelPath.empty() || opts.outPath.empty() || opts.ftype.empty()) {
        usage();
        return 1;
    }

    llama_ftype ftype = LLAMA_FTYPE_MOSTLY_Q6_K;
    if (!parseFtype(opts.ftype, ftype)) {
        std::fprintf(stderr, "unknown ftype: %s\n", opts.ftype.c_str());
        return 1;
    }

    llama_backend_init(false);

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype = ftype;
    params.nthread = opts.threads;
    params.allow_requantize = opts.allowRequantize;
    params.quantize_output_tensor = true;

    std::printf("quantizing %s -> %s (%s, %d threads)\n", opts.modelPath.c_str(),
                opts.outPath.c_str(), opts.ftype.c_str(), opts.threads);

    const int rc = llama_model_quantize(opts.modelPath.c_str(), opts.outPath.c_str(), &params);
    if (rc != 0) {
        std::fprintf(stderr, "quantization failed (%d)\n", rc);
        return 1;
    }

    std::printf("done\n");
    return 0;
}
