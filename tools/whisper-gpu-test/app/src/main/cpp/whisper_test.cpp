#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <signal.h>
#include <unwind.h>
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <adrenotools/driver.h>
#include "whisper.h"

#define TAG "WhisperGpuTest"

typedef void (*PFN_vkGetInstanceProcAddr_t)(void *, const char *);
extern "C" void ggml_vk_set_get_instance_proc_addr(PFN_vkGetInstanceProcAddr_t fn);

namespace {

FILE *g_logFile = nullptr;

void logCallback(enum ggml_log_level level, const char *text, void *) {
    (void) level;
    if (g_logFile != nullptr) {
        std::fputs(text, g_logFile);
        std::fflush(g_logFile);
    }
}

void trace(const char *msg) {
    int fd = open("/sdcard/Android/data/org.futo.whispertest/files/trace.log",
                  O_WRONLY | O_CREAT | O_APPEND, 0666);
    if (fd >= 0) {
        dprintf(fd, "%s\n", msg);
        close(fd);
    }
}

int g_crashFd = -1;
uintptr_t g_libBase = 0;
char g_altStack[64 * 1024];

void crashHandler(int sig, siginfo_t *si, void *ucv) {
    auto *uc = static_cast<ucontext_t *>(ucv);
    const uintptr_t pc = uc ? uc->uc_mcontext.pc : 0;
    const uintptr_t lr = uc ? uc->uc_mcontext.regs[30] : 0;
    const uintptr_t sp = uc ? uc->uc_mcontext.sp : 0;
    char buf[320];
    const int n = snprintf(buf, sizeof(buf),
            "signal=%d code=%d addr=%p pc=0x%lx lr=0x%lx sp=0x%lx base=0x%lx pc_off=0x%lx lr_off=0x%lx\n",
            sig, si ? si->si_code : -1, si ? si->si_addr : nullptr,
            static_cast<unsigned long>(pc), static_cast<unsigned long>(lr),
            static_cast<unsigned long>(sp), static_cast<unsigned long>(g_libBase),
            static_cast<unsigned long>(pc - g_libBase),
            static_cast<unsigned long>(lr - g_libBase));
    if (g_crashFd >= 0) {
        ssize_t ignored = write(g_crashFd, buf, static_cast<size_t>(n));
        (void) ignored;
    }
    _exit(128 + sig);
}

void installCrashHandler() {
    static bool installed = false;
    if (installed) {
        return;
    }
    installed = true;

    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&installCrashHandler), &info)) {
        g_libBase = reinterpret_cast<uintptr_t>(info.dli_fbase);
    }

    g_crashFd = open("/sdcard/Android/data/org.futo.whispertest/files/crash.log",
                     O_WRONLY | O_CREAT | O_APPEND, 0666);

    stack_t ss{};
    ss.ss_sp = g_altStack;
    ss.ss_size = sizeof(g_altStack);
    sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = crashHandler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE}) {
        sigaction(sig, &sa, nullptr);
    }
}

std::string jstring2string(JNIEnv *env, jstring str) {
    if (str == nullptr) {
        return {};
    }
    const char *chars = env->GetStringUTFChars(str, nullptr);
    std::string out(chars ? chars : "");
    if (chars) {
        env->ReleaseStringUTFChars(str, chars);
    }
    return out;
}

uint16_t rd16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

uint32_t rd32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24));
}

struct Wav {
    std::vector<float> samples;
    int sampleRate = 0;
    int channels = 0;
};

bool loadWav(const std::string &path, Wav &wav, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open wav";
        return false;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() < 44 || std::memcmp(data.data(), "RIFF", 4) != 0 ||
        std::memcmp(data.data() + 8, "WAVE", 4) != 0) {
        err = "not a RIFF/WAVE file";
        return false;
    }

    int format = 0;
    int bits = 0;
    const uint8_t *pcm = nullptr;
    size_t pcmBytes = 0;

    size_t off = 12;
    while (off + 8 <= data.size()) {
        const uint8_t *chunk = data.data() + off;
        const uint32_t size = rd32(chunk + 4);
        off += 8;
        if (off + size > data.size()) {
            break;
        }
        if (std::memcmp(chunk, "fmt ", 4) == 0 && size >= 16) {
            format = rd16(data.data() + off);
            wav.channels = rd16(data.data() + off + 2);
            wav.sampleRate = static_cast<int>(rd32(data.data() + off + 4));
            bits = rd16(data.data() + off + 14);
        } else if (std::memcmp(chunk, "data", 4) == 0) {
            pcm = data.data() + off;
            pcmBytes = size;
        }
        off += size + (size & 1u);
    }

    if (format != 1 || bits != 16 || pcm == nullptr) {
        err = "expected PCM16 wav";
        return false;
    }
    if (wav.sampleRate != 16000) {
        err = "expected 16 kHz wav, got " + std::to_string(wav.sampleRate);
        return false;
    }
    if (wav.channels != 1 && wav.channels != 2) {
        err = "unsupported channel count";
        return false;
    }

    const size_t frames = pcmBytes / (2 * wav.channels);
    wav.samples.resize(frames);
    const auto *s16 = reinterpret_cast<const int16_t *>(pcm);
    for (size_t i = 0; i < frames; i++) {
        if (wav.channels == 1) {
            wav.samples[i] = static_cast<float>(s16[i]) / 32768.0f;
        } else {
            const float l = static_cast<float>(s16[i * 2 + 0]);
            const float r = static_cast<float>(s16[i * 2 + 1]);
            wav.samples[i] = (l + r) / 65536.0f;
        }
    }
    return true;
}

std::string runInference(const std::string &modelPath,
                         const std::string &wavPath,
                         int mode,
                         const std::string &driverDir,
                         const std::string &driverName,
                         const std::string &hookDir,
                         const std::string &redirectDir,
                         const std::string &logPath,
                         int threads,
                         int beam) {
    installCrashHandler();
    g_logFile = std::fopen(logPath.c_str(), "w");
    whisper_log_set(logCallback, nullptr);
    Wav wav;
    std::string err;
    if (!loadWav(wavPath, wav, err)) {
        return "wav error: " + err;
    }

    trace("start");
    if (mode == 1) {
        void *vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (vk == nullptr) {
            return std::string("vendor vulkan: dlopen failed: ") + dlerror();
        }
        auto getProc = reinterpret_cast<PFN_vkGetInstanceProcAddr_t>(
                dlsym(vk, "vkGetInstanceProcAddr"));
        if (getProc == nullptr) {
            return "vendor vulkan: vkGetInstanceProcAddr missing";
        }
        ggml_vk_set_get_instance_proc_addr(getProc);
        trace("vendor getproc set");
    }

    if (mode == 2) {
        void *vk = adrenotools_open_libvulkan(
                RTLD_NOW | RTLD_LOCAL,
                ADRENOTOOLS_DRIVER_CUSTOM | ADRENOTOOLS_DRIVER_FILE_REDIRECT,
                nullptr,
                hookDir.c_str(),
                driverDir.c_str(),
                driverName.c_str(),
                redirectDir.c_str(),
                nullptr);
        if (vk == nullptr) {
            return "adrenotools: failed to open custom Vulkan loader";
        }
        auto getProc = reinterpret_cast<PFN_vkGetInstanceProcAddr_t>(
                dlsym(vk, "vkGetInstanceProcAddr"));
        if (getProc == nullptr) {
            return "adrenotools: vkGetInstanceProcAddr missing";
        }
        ggml_vk_set_get_instance_proc_addr(getProc);
        trace("turnip getproc set");
    }

    const bool useGpu = mode != 0;
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = useGpu;

    trace("calling whisper_init");
    const int64_t loadStart = ggml_time_us();
    whisper_context *ctx = nullptr;
    try {
        ctx = whisper_init_from_file_with_params(modelPath.c_str(), cparams);
    } catch (const std::exception &e) {
        return std::string("init exception: ") + e.what();
    } catch (...) {
        return "init exception";
    }
    const int64_t loadEnd = ggml_time_us();
    trace("whisper_init returned");
    if (ctx == nullptr) {
        return std::string("failed to init model (gpu=") + (useGpu ? "1" : "0") + ")";
    }

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_special = false;
    wparams.print_timestamps = false;
    wparams.max_tokens = 256;
    wparams.n_threads = threads;
    wparams.temperature_inc = 0.0f;
    wparams.suppress_blank = false;
    wparams.no_timestamps = wav.samples.size() < static_cast<size_t>(16000) * 25;
    wparams.language = "en";
    wparams.beam_search.beam_size = beam;
    wparams.greedy.best_of = beam;
    wparams.audio_ctx = std::max(160, std::min(1500,
            static_cast<int>(std::ceil(static_cast<double>(wav.samples.size()) / 320.0)) + 32));

    const int64_t inferStart = ggml_time_us();
    const int rc = whisper_full(ctx, wparams, wav.samples.data(), static_cast<int>(wav.samples.size()));
    const int64_t inferEnd = ggml_time_us();

    std::string text;
    if (rc == 0) {
        const int nSegments = whisper_full_n_segments(ctx);
        for (int i = 0; i < nSegments; i++) {
            text += whisper_full_get_segment_text(ctx, i);
        }
    }

    const double audioSeconds = static_cast<double>(wav.samples.size()) / 16000.0;
    const double loadMs = (loadEnd - loadStart) / 1000.0;
    const double inferMs = (inferEnd - inferStart) / 1000.0;
    const double rtf = audioSeconds > 0 ? (inferMs / 1000.0) / audioSeconds : 0.0;

    whisper_free(ctx);

    if (rc != 0) {
        return "whisper_full failed rc=" + std::to_string(rc);
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "gpu=%d load_ms=%.1f infer_ms=%.1f audio_s=%.2f rtf=%.3f",
                  useGpu ? 1 : 0, loadMs, inferMs, audioSeconds, rtf);
    return std::string(buf) + "\ntext=" + text;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_org_futo_whispertest_MainActivity_nativeRun(
        JNIEnv *env, jclass,
        jstring modelPath, jstring wavPath, jint mode,
        jstring driverDir, jstring driverName, jstring hookDir, jstring redirectDir,
        jstring logPath, jint threads, jint beam) {
    const std::string result = runInference(
            jstring2string(env, modelPath),
            jstring2string(env, wavPath),
            mode,
            jstring2string(env, driverDir),
            jstring2string(env, driverName),
            jstring2string(env, hookDir),
            jstring2string(env, redirectDir),
            jstring2string(env, logPath),
            threads,
            beam);
    return env->NewStringUTF(result.c_str());
}
