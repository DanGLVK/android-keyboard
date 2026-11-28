cmake_minimum_required(VERSION 3.22)
project(latinime)

# ------------------------------------------------------------------
# Build options
# ------------------------------------------------------------------
option(EXT_BUILD        "External build" OFF)
option(EXT_BUILD_ASAN   "External build with ASAN" OFF)
option(FLAG_DBG         "Enable debug build" OFF)
option(FLAG_DO_PROFILE  "Enable profiling build" OFF)


# ------------------------------------------------------------------
# Global build settings
# ------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_ANDROID_STL_TYPE c++_static)

# We always use optimization because GGML would otherwise run at an unusable speed.
# AGP builds release as RelWithDebInfo, so the RELEASE flags alone never apply
# to the shipped APK; keep both in sync.
set(CMAKE_C_FLAGS_RELEASE           "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE         "-O3 -DNDEBUG")
set(CMAKE_C_FLAGS_RELWITHDEBINFO    "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO  "-O3 -DNDEBUG")

# Thin LTO only for the shipped release configuration; debug builds link much
# faster without it.
add_compile_options($<$<CONFIG:RelWithDebInfo>:-flto=thin>)
add_link_options($<$<CONFIG:RelWithDebInfo>:-flto=thin>)

if(EXT_BUILD)
    set(CMAKE_C_FLAGS_DEBUG   "-O0 -ggdb")
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -ggdb")
    find_package(JNI REQUIRED)
else()
    set(CMAKE_C_FLAGS_DEBUG   "-O1 -ggdb")
    set(CMAKE_CXX_FLAGS_DEBUG "-O1 -ggdb")
endif()

add_compile_options(
        -Wall -Wextra -Weffc++ -Wformat=2 -Wcast-qual -Wcast-align
        -Wwrite-strings -Wfloat-equal -Wpointer-arith -Winit-self
        -Wredundant-decls -Woverloaded-virtual -Wsign-promo
        -Wno-system-headers -Wno-deprecated-copy
        -Wno-unused-parameter -Wno-unused-function
        -Wno-vla-cxx-extension
        -fexceptions
        -DHAVE_PTHREAD
)

if(EXT_BUILD_ASAN)
    add_compile_options(-fsanitize=address)
    add_link_options(-fsanitize=address)
endif()

# Enable NEON unconditionally (same as LOCAL_ARM_NEON := true)
if(${ANDROID_ABI} MATCHES "armeabi-v7a")
    add_compile_options(-mfpu=neon)
endif()

# Enable the ARMv8.2 dot-product kernels in ggml (SDOT/UDOT). Phones from
# ~2018 onward (Cortex-A75/A55 and newer) support this; ARMv8.0 devices such
# as Cortex-A53/A72/A73 do not and would fault in voice input. This build is
# arm64-only, so leave the other ABIs generic.
if(${ANDROID_ABI} STREQUAL "arm64-v8a")
    add_compile_options(-march=armv8.2-a+dotprod -mtune=cortex-a76)
endif()

# ------------------------------------------------------------------
# Source files
# ------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/NativeFileList.cmake)

# ------------------------------------------------------------------
# Static library: libjni_latinime_common_static
# ------------------------------------------------------------------
add_library(jni_latinime_common_static STATIC ${LATIN_IME_CORE_SRC_FILES})

target_include_directories(jni_latinime_common_static PRIVATE ${LATIN_IME_CORE_INCLUDE})
if(EXT_BUILD)
    target_include_directories(jni_latinime_common_static PRIVATE ${JNI_INCLUDE_DIRS})
endif()

if(FLAG_DO_PROFILE)
    message(STATUS "Making profiling version of native library")
    target_compile_definitions(jni_latinime_common_static PRIVATE FLAG_DO_PROFILE)
    target_compile_options(jni_latinime_common_static PRIVATE -funwind-tables)
elseif(FLAG_DBG)
    message(STATUS "Making debug version of native library")
    target_compile_definitions(jni_latinime_common_static PRIVATE FLAG_DBG)
endif()

# ------------------------------------------------------------------
# Shared library: libjni_whisper.so (upstream whisper.cpp + ggml CPU)
#
# Kept separate from libjni_latinime.so because the keyboard's transformer
# language model still links the older ggml API. The whisper library exports
# only whisper_* symbols; its ggml_* symbols are hidden, so the two ggml
# implementations can coexist in the same process.
# ------------------------------------------------------------------
set(WHISPER_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/whisper)
set(WHISPER_GGML ${WHISPER_ROOT}/ggml)

set(WHISPER_CPU_SOURCES
        ${WHISPER_GGML}/src/ggml-cpu/ggml-cpu.c
        ${WHISPER_GGML}/src/ggml-cpu/ggml-cpu.cpp
        ${WHISPER_GGML}/src/ggml-cpu/repack.cpp
        ${WHISPER_GGML}/src/ggml-cpu/quants.c
        ${WHISPER_GGML}/src/ggml-cpu/traits.cpp
        ${WHISPER_GGML}/src/ggml-cpu/binary-ops.cpp
        ${WHISPER_GGML}/src/ggml-cpu/unary-ops.cpp
        ${WHISPER_GGML}/src/ggml-cpu/vec.cpp
        ${WHISPER_GGML}/src/ggml-cpu/ops.cpp)

if(${ANDROID_ABI} MATCHES "arm")
    list(APPEND WHISPER_CPU_SOURCES
            ${WHISPER_GGML}/src/ggml-cpu/arch/arm/quants.c
            ${WHISPER_GGML}/src/ggml-cpu/arch/arm/repack.cpp
            ${WHISPER_GGML}/src/ggml-cpu/arch/arm/cpu-feats.cpp)
elseif(${ANDROID_ABI} MATCHES "x86")
    list(APPEND WHISPER_CPU_SOURCES
            ${WHISPER_GGML}/src/ggml-cpu/arch/x86/quants.c
            ${WHISPER_GGML}/src/ggml-cpu/arch/x86/repack.cpp
            ${WHISPER_GGML}/src/ggml-cpu/arch/x86/cpu-feats.cpp)
endif()

add_library(jni_whisper SHARED
        ${WHISPER_ROOT}/src/whisper.cpp
        ${WHISPER_GGML}/src/ggml.c
        ${WHISPER_GGML}/src/ggml.cpp
        ${WHISPER_GGML}/src/ggml-alloc.c
        ${WHISPER_GGML}/src/ggml-backend.cpp
        ${WHISPER_GGML}/src/ggml-backend-reg.cpp
        ${WHISPER_GGML}/src/ggml-opt.cpp
        ${WHISPER_GGML}/src/ggml-threading.cpp
        ${WHISPER_GGML}/src/ggml-quants.c
        ${WHISPER_GGML}/src/gguf.cpp
        ${WHISPER_CPU_SOURCES})

target_include_directories(jni_whisper PRIVATE
        ${WHISPER_ROOT}/include
        ${WHISPER_GGML}/include
        ${WHISPER_GGML}/src
        ${WHISPER_GGML}/src/ggml-cpu)

target_compile_definitions(jni_whisper PRIVATE
        WHISPER_SHARED
        GGML_USE_CPU
        GGML_USE_CPU_REPACK
        GGML_SCHED_MAX_COPIES=4
        HAVE_PTHREAD)

# Keep every whisper/ggml symbol except the public whisper_* API private so
# this library cannot interpose the older ggml symbols in libjni_latinime.so.
set_target_properties(jni_whisper PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)

target_link_options(jni_whisper PRIVATE -Wl,-Bsymbolic-functions)
target_link_libraries(jni_whisper PRIVATE log m dl)

# ------------------------------------------------------------------
# Shared library: libjni_latinime.so
# ------------------------------------------------------------------
if(NOT EXT_BUILD)
    add_library(jni_latinime SHARED ${LATIN_IME_JNI_SRC_FILES})

    target_include_directories(jni_latinime PRIVATE ${LATIN_IME_JNI_INCLUDE})

    target_link_libraries(jni_latinime
            jni_latinime_common_static
            jni_whisper
            log
            dl)
endif()