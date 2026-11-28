// Re-quantize a whisper GGML model without a detour through f16.
//
// The model shipped by FUTO is already Q8_0, and upstream's `quantize` example
// refuses to quantize an already-quantized file.  This tool streams the GGML
// container, dequantizes each tensor row to f32, and re-quantizes it to the
// requested type.  Tensor names and the container layout are preserved so the
// LatinIME copy of whisper.cpp can load the result unchanged.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include "ggml.h"
extern "C" {
#include "ggml-quants.h"
}

namespace {

constexpr uint32_t kGgmlMagic = 0x67676d6cu;

struct HParams {
    int32_t n_vocab;
    int32_t n_audio_ctx;
    int32_t n_audio_state;
    int32_t n_audio_head;
    int32_t n_audio_layer;
    int32_t n_text_ctx;
    int32_t n_text_state;
    int32_t n_text_head;
    int32_t n_text_layer;
    int32_t n_mels;
    int32_t ftype;
};

[[noreturn]] void die(const char * msg) {
    std::fprintf(stderr, "requantize: %s\n", msg);
    std::exit(1);
}

template <typename T>
void readExact(std::ifstream & f, T & v, const char * what) {
    f.read(reinterpret_cast<char *>(&v), sizeof(T));
    if (!f) die(what);
}

void readBytes(std::ifstream & f, void * dst, size_t n, const char * what) {
    f.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(n));
    if (!f) die(what);
}

void writeBytes(std::ofstream & f, const void * src, size_t n, const char * what) {
    f.write(reinterpret_cast<const char *>(src), static_cast<std::streamsize>(n));
    if (!f) die(what);
}

bool dequantizeToF32(int type, const uint8_t * src, float * dst, int64_t nelements) {
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<size_t>(nelements) * sizeof(float));
            return true;
        case GGML_TYPE_F16: {
            const auto * h = reinterpret_cast<const ggml_fp16_t *>(src);
            for (int64_t i = 0; i < nelements; ++i) dst[i] = ggml_fp16_to_fp32(h[i]);
            return true;
        }
        case GGML_TYPE_Q4_0:
            dequantize_row_q4_0(reinterpret_cast<const block_q4_0 *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q4_1:
            dequantize_row_q4_1(reinterpret_cast<const block_q4_1 *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q5_0:
            dequantize_row_q5_0(reinterpret_cast<const block_q5_0 *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q5_1:
            dequantize_row_q5_1(reinterpret_cast<const block_q5_1 *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q8_0:
            dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q2_K:
            dequantize_row_q2_K(reinterpret_cast<const block_q2_K *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q3_K:
            dequantize_row_q3_K(reinterpret_cast<const block_q3_K *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q4_K:
            dequantize_row_q4_K(reinterpret_cast<const block_q4_K *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q5_K:
            dequantize_row_q5_K(reinterpret_cast<const block_q5_K *>(src), dst, static_cast<int>(nelements));
            return true;
        case GGML_TYPE_Q6_K:
            dequantize_row_q6_K(reinterpret_cast<const block_q6_K *>(src), dst, static_cast<int>(nelements));
            return true;
        default:
            return false;
    }
}

const char * typeName(ggml_type t) {
    return ggml_type_name(t);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr,
                     "usage: requantize INPUT.bin OUTPUT.bin TYPE\n"
                     "  TYPE: q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, f16\n");
        return 2;
    }

    const std::string input = argv[1];
    const std::string output = argv[2];
    const std::string typeArg = argv[3];

    enum ggml_type qtype;
    enum ggml_ftype ftype;
    if (typeArg == "q8_0")      { qtype = GGML_TYPE_Q8_0; ftype = GGML_FTYPE_MOSTLY_Q8_0; }
    else if (typeArg == "q6_k") { qtype = GGML_TYPE_Q6_K; ftype = GGML_FTYPE_MOSTLY_Q6_K; }
    else if (typeArg == "q5_k") { qtype = GGML_TYPE_Q5_K; ftype = GGML_FTYPE_MOSTLY_Q5_K; }
    else if (typeArg == "q5_1") { qtype = GGML_TYPE_Q5_1; ftype = GGML_FTYPE_MOSTLY_Q5_1; }
    else if (typeArg == "q5_0") { qtype = GGML_TYPE_Q5_0; ftype = GGML_FTYPE_MOSTLY_Q5_0; }
    else if (typeArg == "q4_k") { qtype = GGML_TYPE_Q4_K; ftype = GGML_FTYPE_MOSTLY_Q4_K; }
    else if (typeArg == "q4_1") { qtype = GGML_TYPE_Q4_1; ftype = GGML_FTYPE_MOSTLY_Q4_1; }
    else if (typeArg == "q4_0") { qtype = GGML_TYPE_Q4_0; ftype = GGML_FTYPE_MOSTLY_Q4_0; }
    else if (typeArg == "f16")  { qtype = GGML_TYPE_F16;  ftype = GGML_FTYPE_MOSTLY_F16; }
    else if (typeArg == "f32")  { qtype = GGML_TYPE_F32;  ftype = GGML_FTYPE_ALL_F32; }
    else die("unknown target type");

    std::ifstream fin(input, std::ios::binary);
    if (!fin) die("cannot open input");
    std::ofstream fout(output, std::ios::binary | std::ios::trunc);
    if (!fout) die("cannot open output");

    // ggml keeps a 64K-entry f16->f32 lookup table that is populated by
    // ggml_init().  Without this, every dequantized weight is zero.
    ggml_init_params initParams = {
            /* .mem_size   = */ 1024 * 1024,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
    };
    ggml_context * initCtx = ggml_init(initParams);
    if (!initCtx) die("ggml_init failed");

    uint32_t magic = 0;
    readExact(fin, magic, "cannot read magic");
    if (magic != kGgmlMagic) die("bad GGML magic");
    writeBytes(fout, &magic, sizeof(magic), "cannot write magic");

    HParams hp{};
    readBytes(fin, &hp, sizeof(hp), "cannot read hparams");
    hp.ftype = GGML_QNT_VERSION * GGML_QNT_VERSION_FACTOR + static_cast<int32_t>(ftype);
    writeBytes(fout, &hp, sizeof(hp), "cannot write hparams");

    std::fprintf(stderr, "model: vocab=%d audio=%d/%d text=%d/%d -> %s\n",
                 hp.n_vocab, hp.n_audio_layer, hp.n_audio_state,
                 hp.n_text_layer, hp.n_text_state, typeName(qtype));

    // mel filters
    int32_t n_mel = 0, n_fft = 0;
    readExact(fin, n_mel, "cannot read mel n_mel");
    readExact(fin, n_fft, "cannot read mel n_fft");
    writeBytes(fout, &n_mel, sizeof(n_mel), "cannot write mel n_mel");
    writeBytes(fout, &n_fft, sizeof(n_fft), "cannot write mel n_fft");
    const size_t melFloats = static_cast<size_t>(n_mel) * static_cast<size_t>(n_fft);
    std::vector<float> mel(melFloats);
    readBytes(fin, mel.data(), melFloats * sizeof(float), "cannot read mel data");
    writeBytes(fout, mel.data(), melFloats * sizeof(float), "cannot write mel data");

    // vocabulary
    int32_t nVocab = 0;
    readExact(fin, nVocab, "cannot read vocab size");
    writeBytes(fout, &nVocab, sizeof(nVocab), "cannot write vocab size");
    for (int32_t i = 0; i < nVocab; ++i) {
        uint32_t len = 0;
        readExact(fin, len, "cannot read vocab entry length");
        writeBytes(fout, &len, sizeof(len), "cannot write vocab entry length");
        std::vector<char> word(len);
        if (len) readBytes(fin, word.data(), len, "cannot read vocab entry");
        if (len) writeBytes(fout, word.data(), len, "cannot write vocab entry");
    }

    const std::vector<std::string> toSkip = {
        "encoder.conv1.bias",
        "encoder.conv2.bias",
        "encoder.positional_embedding",
        "decoder.positional_embedding",
    };

    size_t totalIn = 0, totalOut = 0;
    int nTensors = 0;

    std::vector<uint8_t> src;
    std::vector<float> f32;
    std::vector<uint8_t> dst;

    while (true) {
        int32_t nDims = 0;
        fin.read(reinterpret_cast<char *>(&nDims), sizeof(nDims));
        if (fin.eof()) break;
        if (!fin) die("cannot read tensor n_dims");
        if (nDims < 1 || nDims > 4) die("invalid tensor n_dims");

        int32_t nameLen = 0;
        int32_t srcType = 0;
        readExact(fin, nameLen, "cannot read tensor name length");
        readExact(fin, srcType, "cannot read tensor type");
        int32_t ne[4] = {1, 1, 1, 1};
        for (int d = 0; d < nDims; ++d) readExact(fin, ne[d], "cannot read tensor dims");

        std::string name(static_cast<size_t>(nameLen), '\0');
        if (nameLen) readBytes(fin, name.data(), static_cast<size_t>(nameLen), "cannot read tensor name");

        int64_t nelements = 1;
        for (int d = 0; d < nDims; ++d) nelements *= ne[d];

        bool quantize = (nDims == 2);
        for (const auto & skip : toSkip) {
            if (name == skip) { quantize = false; break; }
        }

        const enum ggml_type st = static_cast<enum ggml_type>(srcType);
        const int srcBlock = ggml_blck_size(st);
        const size_t srcTypeSize = ggml_type_size(st);
        if (srcBlock <= 0 || srcTypeSize == 0) die("unknown source tensor type");
        if (nelements % srcBlock != 0) die("tensor size is not block aligned");
        const size_t srcBytes = static_cast<size_t>(nelements / srcBlock) * srcTypeSize;
        totalIn += srcBytes;

        src.resize(srcBytes);
        readBytes(fin, src.data(), srcBytes, "cannot read tensor data");

        int32_t outType = srcType;
        size_t outBytes = srcBytes;
        dst = src;

        if (quantize && qtype != srcType) {
            f32.resize(static_cast<size_t>(nelements));
            if (!dequantizeToF32(srcType, src.data(), f32.data(), nelements)) {
                die("cannot dequantize source tensor");
            }

            if (qtype == GGML_TYPE_F16) {
                dst.resize(static_cast<size_t>(nelements) * sizeof(ggml_fp16_t));
                ggml_fp32_to_fp16_row(f32.data(),
                                      reinterpret_cast<ggml_fp16_t *>(dst.data()),
                                      static_cast<int>(nelements));
                outType = GGML_TYPE_F16;
                outBytes = dst.size();
            } else {
                const int64_t rowLen = ne[0];
                const int64_t rows = nelements / rowLen;
                const int block = ggml_blck_size(qtype);
                if (rowLen % block != 0) {
                    std::fprintf(stderr,
                                 "  keeping %s in %s (row length %lld is not a multiple of %d)\n",
                                 name.c_str(), typeName(st), static_cast<long long>(rowLen), block);
                } else {
                    const size_t rowBytes = ggml_type_size(qtype) *
                                            static_cast<size_t>(rowLen) /
                                            static_cast<size_t>(block);
                    dst.assign(rowBytes * static_cast<size_t>(rows), 0);
                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t hist[16] = {0};
                        const size_t written = ggml_quantize_chunk(
                                qtype, f32.data(), dst.data(),
                                static_cast<int>(r * rowLen),
                                static_cast<int>(rowLen), hist);
                        if (written != rowBytes) die("unexpected quantized row size");
                    }
                    outType = qtype;
                    outBytes = dst.size();
                }
            }
        }

        totalOut += outBytes;

        writeBytes(fout, &nDims, sizeof(nDims), "cannot write n_dims");
        writeBytes(fout, &nameLen, sizeof(nameLen), "cannot write name length");
        writeBytes(fout, &outType, sizeof(outType), "cannot write tensor type");
        for (int d = 0; d < nDims; ++d) writeBytes(fout, &ne[d], sizeof(ne[d]), "cannot write dims");
        if (nameLen) writeBytes(fout, name.data(), static_cast<size_t>(nameLen), "cannot write name");
        writeBytes(fout, dst.data(), dst.size(), "cannot write tensor data");

        ++nTensors;
        if (nTensors % 20 == 0) std::fprintf(stderr, "\r  %d tensors", nTensors);
    }

    std::fprintf(stderr, "\r  %d tensors, %.1f MiB -> %.1f MiB\n",
                 nTensors, totalIn / 1048576.0, totalOut / 1048576.0);
    ggml_free(initCtx);
    return 0;
}
