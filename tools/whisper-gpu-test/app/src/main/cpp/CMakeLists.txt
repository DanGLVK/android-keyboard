cmake_minimum_required(VERSION 3.22)
project(whisper_test C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../.." ABSOLUTE)
set(PREBUILT "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/${ANDROID_ABI}")

# Build libadrenotools and its hook libraries. The hook libraries must be
# packaged as shared libraries and extracted to nativeLibraryDir; the app's
# useLegacyPackaging=true setting takes care of that.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/libadrenotools adrenotools_build)

add_library(whisper_test SHARED whisper_test.cpp)

target_include_directories(whisper_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt/ggml/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libadrenotools/include")

target_compile_options(whisper_test PRIVATE
        -O3 -DNDEBUG
        -march=armv8.2-a+dotprod
        -mtune=cortex-a76
        -flto=thin)

target_link_options(whisper_test PRIVATE -flto=thin)

target_link_libraries(whisper_test PRIVATE
        -Wl,--start-group
        "${PREBUILT}/libwhisper.a"
        "${PREBUILT}/libggml.a"
        "${PREBUILT}/libggml-vulkan.a"
        "${PREBUILT}/libggml-cpu.a"
        "${PREBUILT}/libggml-base.a"
        adrenotools
        linkernsbypass
        -Wl,--end-group
        android
        log
        dl
        m)
