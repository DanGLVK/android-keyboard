cmake_minimum_required(VERSION 3.16)
project(lm_harness C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Host harness for the keyboard's transformer language model. It links the same
# ggml/llama/SentencePiece sources as native/jni/src/ggml, so the numbers are
# produced by the code the app actually ships (only the CPU feature set differs).

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(GGML_DIR "${REPO_ROOT}/native/jni/src/ggml")
set(SRC_DIR "${REPO_ROOT}/native/jni/src")

set(PROTOBUF_SOURCES
    "${SRC_DIR}/third_party/protobuf-lite/arena.cc"
    "${SRC_DIR}/third_party/protobuf-lite/arenastring.cc"
    "${SRC_DIR}/third_party/protobuf-lite/bytestream.cc"
    "${SRC_DIR}/third_party/protobuf-lite/coded_stream.cc"
    "${SRC_DIR}/third_party/protobuf-lite/common.cc"
    "${SRC_DIR}/third_party/protobuf-lite/extension_set.cc"
    "${SRC_DIR}/third_party/protobuf-lite/generated_enum_util.cc"
    "${SRC_DIR}/third_party/protobuf-lite/generated_message_table_driven_lite.cc"
    "${SRC_DIR}/third_party/protobuf-lite/generated_message_util.cc"
    "${SRC_DIR}/third_party/protobuf-lite/implicit_weak_message.cc"
    "${SRC_DIR}/third_party/protobuf-lite/int128.cc"
    "${SRC_DIR}/third_party/protobuf-lite/io_win32.cc"
    "${SRC_DIR}/third_party/protobuf-lite/message_lite.cc"
    "${SRC_DIR}/third_party/protobuf-lite/parse_context.cc"
    "${SRC_DIR}/third_party/protobuf-lite/repeated_field.cc"
    "${SRC_DIR}/third_party/protobuf-lite/status.cc"
    "${SRC_DIR}/third_party/protobuf-lite/statusor.cc"
    "${SRC_DIR}/third_party/protobuf-lite/stringpiece.cc"
    "${SRC_DIR}/third_party/protobuf-lite/stringprintf.cc"
    "${SRC_DIR}/third_party/protobuf-lite/structurally_valid.cc"
    "${SRC_DIR}/third_party/protobuf-lite/strutil.cc"
    "${SRC_DIR}/third_party/protobuf-lite/time.cc"
    "${SRC_DIR}/third_party/protobuf-lite/wire_format_lite.cc"
    "${SRC_DIR}/third_party/protobuf-lite/zero_copy_stream.cc"
    "${SRC_DIR}/third_party/protobuf-lite/zero_copy_stream_impl.cc"
    "${SRC_DIR}/third_party/protobuf-lite/zero_copy_stream_impl_lite.cc")

set(SENTENCEPIECE_SOURCES
    "${SRC_DIR}/sentencepiece/builtin_pb/sentencepiece_model.pb.cc"
    "${SRC_DIR}/sentencepiece/builtin_pb/sentencepiece.pb.cc"
    "${SRC_DIR}/sentencepiece/bpe_model.cc"
    "${SRC_DIR}/sentencepiece/char_model.cc"
    "${SRC_DIR}/sentencepiece/error.cc"
    "${SRC_DIR}/sentencepiece/filesystem.cc"
    "${SRC_DIR}/sentencepiece/model_factory.cc"
    "${SRC_DIR}/sentencepiece/model_interface.cc"
    "${SRC_DIR}/sentencepiece/normalizer.cc"
    "${SRC_DIR}/sentencepiece/sentencepiece_processor.cc"
    "${SRC_DIR}/sentencepiece/unigram_model.cc"
    "${SRC_DIR}/sentencepiece/util.cc"
    "${SRC_DIR}/sentencepiece/word_model.cc")

# Shared by the evaluator and the quantizer: the exact runtime from the APK.
add_library(lm-harness-core STATIC
    "${GGML_DIR}/LanguageModel.cpp"
    "${GGML_DIR}/ModelMeta.cpp"
    "${GGML_DIR}/context.cpp"
    "${GGML_DIR}/ggml.c"
    "${GGML_DIR}/ggml-alloc.c"
    "${GGML_DIR}/ggml-quants.c"
    "${GGML_DIR}/ggml-backend.c"
    "${GGML_DIR}/llama.cpp"
    ${PROTOBUF_SOURCES}
    ${SENTENCEPIECE_SOURCES})

target_include_directories(lm-harness-core PUBLIC
    "${SRC_DIR}"
    "${GGML_DIR}"
    "${SRC_DIR}/sentencepiece/builtin_pb"
    "${SRC_DIR}/third_party"
    "${SRC_DIR}/third_party/protobuf-lite"
    "${SRC_DIR}/third_party/absl")

# Match the app: -O3, no sanitizers, plain NDEBUG. The Android build adds
# -march=armv8.2-a+dotprod for arm64; on a host the compiler's defaults apply,
# so absolute timings are not comparable across machines, only within a run.
target_compile_options(lm-harness-core PUBLIC
    -O3 -DNDEBUG
    -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare
    -Wno-unused-variable)

target_compile_definitions(lm-harness-core PUBLIC
    HAVE_PTHREAD
    _GNU_SOURCE)

# Match the APK on arm64 so phone timings reflect the shipped kernels.
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(lm-harness-core PUBLIC -march=armv8.2-a+dotprod -mtune=cortex-a76)
endif()

add_executable(lm-harness main.cpp)
target_link_libraries(lm-harness PRIVATE lm-harness-core)

add_executable(lm-quantize quantize.cpp)
target_link_libraries(lm-quantize PRIVATE lm-harness-core)

find_package(Threads REQUIRED)
target_link_libraries(lm-harness-core PUBLIC Threads::Threads)
if(ANDROID)
    target_link_libraries(lm-harness-core PUBLIC log)
endif()
