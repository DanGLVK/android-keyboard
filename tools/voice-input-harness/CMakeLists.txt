cmake_minimum_required(VERSION 3.16)
project(voice_input_harness C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(LEGACY_GGML_DIR "${REPO_ROOT}/native/jni/src/ggml")
set(WHISPER_DIR "${REPO_ROOT}/native/jni/whisper")
set(WHISPER_GGML_DIR "${WHISPER_DIR}/ggml")

# ---------------------------------------------------------------------------
# Current backend: whisper.cpp/ggml from native/jni/whisper (same as the app).
# ---------------------------------------------------------------------------
set(WHISPER_CPU_SOURCES
    "${WHISPER_GGML_DIR}/src/ggml-cpu/ggml-cpu.c"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/ggml-cpu.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/repack.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/quants.c"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/traits.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/binary-ops.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/unary-ops.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/vec.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-cpu/ops.cpp"
)

if(ANDROID_ABI MATCHES "arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm")
    list(APPEND WHISPER_CPU_SOURCES
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/arm/quants.c"
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/arm/repack.cpp"
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/arm/cpu-feats.cpp")
elseif(ANDROID_ABI MATCHES "x86" OR CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|x86")
    list(APPEND WHISPER_CPU_SOURCES
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/x86/quants.c"
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/x86/repack.cpp"
        "${WHISPER_GGML_DIR}/src/ggml-cpu/arch/x86/cpu-feats.cpp")
endif()

add_executable(voice-input-harness
    harness.cpp
    "${WHISPER_DIR}/src/whisper.cpp"
    "${WHISPER_GGML_DIR}/src/ggml.c"
    "${WHISPER_GGML_DIR}/src/ggml.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-alloc.c"
    "${WHISPER_GGML_DIR}/src/ggml-backend.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-backend-reg.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-opt.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-threading.cpp"
    "${WHISPER_GGML_DIR}/src/ggml-quants.c"
    "${WHISPER_GGML_DIR}/src/gguf.cpp"
    ${WHISPER_CPU_SOURCES}
)

target_include_directories(voice-input-harness PRIVATE
    "${WHISPER_DIR}/include"
    "${WHISPER_GGML_DIR}/include"
    "${WHISPER_GGML_DIR}/src"
    "${WHISPER_GGML_DIR}/src/ggml-cpu"
    "${REPO_ROOT}/native/jni/src"
)

target_compile_definitions(voice-input-harness PRIVATE
    HARNESS_NEW_WHISPER
    GGML_USE_CPU
    GGML_USE_CPU_REPACK
    GGML_SCHED_MAX_COPIES=4
    HAVE_PTHREAD
    _GNU_SOURCE
)

# Match the Android build's optimisation level.  FORTIFY/stack protector are
# deliberately omitted: production builds omit them too, so timings are
# comparable.
target_compile_options(voice-input-harness PRIVATE
    -O3 -DNDEBUG
    -Wno-unused-function -Wno-unused-parameter
)

if(ANDROID)
    target_link_libraries(voice-input-harness PRIVATE m log)
else()
    target_link_libraries(voice-input-harness PRIVATE m pthread)
endif()

# ---------------------------------------------------------------------------
# Legacy backend: the pre-v1.7.6 whisper.cpp still used by older branches.
# Kept for A/B comparisons against the current app backend.
# ---------------------------------------------------------------------------
add_executable(voice-input-harness-legacy
    harness.cpp
    "${LEGACY_GGML_DIR}/ggml.c"
    "${LEGACY_GGML_DIR}/ggml-alloc.c"
    "${LEGACY_GGML_DIR}/ggml-quants.c"
    "${LEGACY_GGML_DIR}/ggml-backend.c"
    "${LEGACY_GGML_DIR}/whisper.cpp"
)

target_include_directories(voice-input-harness-legacy PRIVATE
    "${LEGACY_GGML_DIR}"
    "${REPO_ROOT}/native/jni/src"
)

target_compile_options(voice-input-harness-legacy PRIVATE
    -O3 -DNDEBUG -DHAVE_PTHREAD
    -Wno-unused-function -Wno-unused-parameter
)

if(ANDROID)
    target_link_libraries(voice-input-harness-legacy PRIVATE m log)
else()
    target_link_libraries(voice-input-harness-legacy PRIVATE m pthread)
endif()

add_executable(requantize
    requantize.cpp
    "${LEGACY_GGML_DIR}/ggml.c"
    "${LEGACY_GGML_DIR}/ggml-alloc.c"
    "${LEGACY_GGML_DIR}/ggml-quants.c"
    "${LEGACY_GGML_DIR}/ggml-backend.c"
)

target_include_directories(requantize PRIVATE
    "${LEGACY_GGML_DIR}"
    "${REPO_ROOT}/native/jni/src"
)

target_compile_options(requantize PRIVATE
    -O3 -DNDEBUG -DHAVE_PTHREAD
    -Drestrict=__restrict__
    -Wno-unused-function -Wno-unused-parameter
)

target_link_libraries(requantize PRIVATE m pthread)
