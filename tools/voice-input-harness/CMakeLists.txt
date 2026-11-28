cmake_minimum_required(VERSION 3.16)
project(voice_input_harness C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(GGML_DIR "${REPO_ROOT}/native/jni/src/ggml")

add_executable(voice-input-harness
    harness.cpp
    "${GGML_DIR}/ggml.c"
    "${GGML_DIR}/ggml-alloc.c"
    "${GGML_DIR}/ggml-quants.c"
    "${GGML_DIR}/ggml-backend.c"
    "${GGML_DIR}/whisper.cpp"
)

target_include_directories(voice-input-harness PRIVATE
    "${GGML_DIR}"
    "${REPO_ROOT}/native/jni/src"
)

# Match the Android build's optimisation level.  FORTIFY/stack protector are
# deliberately omitted: production builds omit them too, so timings are
# comparable.
target_compile_options(voice-input-harness PRIVATE
    -O3 -DNDEBUG -DHAVE_PTHREAD
    -Wno-unused-function -Wno-unused-parameter
)

# Android has no separate libpthread and needs liblog for the AKLOG macros.
if(ANDROID)
    target_link_libraries(voice-input-harness PRIVATE m log)
else()
    target_link_libraries(voice-input-harness PRIVATE m pthread)
endif()

add_executable(requantize
    requantize.cpp
    "${GGML_DIR}/ggml.c"
    "${GGML_DIR}/ggml-alloc.c"
    "${GGML_DIR}/ggml-quants.c"
    "${GGML_DIR}/ggml-backend.c"
)

target_include_directories(requantize PRIVATE
    "${GGML_DIR}"
    "${REPO_ROOT}/native/jni/src"
)

target_compile_options(requantize PRIVATE
    -O3 -DNDEBUG -DHAVE_PTHREAD
    -Drestrict=__restrict__
    -Wno-unused-function -Wno-unused-parameter
)

target_link_libraries(requantize PRIVATE m pthread)
