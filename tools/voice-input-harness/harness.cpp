// Voice input test harness for the FUTO Keyboard Whisper model.
//
// Mirrors the parameters used by
//   native/jni/org_futo_voiceinput_WhisperGGML.cpp
// but runs on the host so a corpus can be benchmarked without an Android
// device.  Audio must be 16 kHz mono (the app records 16 kHz mono PCM16 and
// converts to float by dividing by 32767).
//
// Output is JSON Lines: one object per audio clip, so it can be post-processed
// by run_bench.py.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

#include "whisper.h"

namespace {

constexpr int kSampleRate = 16000;

struct Options {
    std::string model;
    std::string wav;
    std::string manifest;
    std::string language = "en";
    std::string prompt;
    std::string glossaryFile;
    std::string output;
    int beam = 5;          // 0 = greedy
    int bestOf = -1;       // default: same as beam for beam search, 1 for greedy
    int threads = 0;       // 0 = auto
    int maxTokens = 256;
    int audioCtx = -1;     // -1 = app formula, 0 = model default, >0 = explicit
    int minAudioCtx = 160; // app clamps to 160
    int audioCtxPad = 32;  // app pads the estimate by 32 frames
    double trimThresholdDb = 0.0; // 0 = disabled, e.g. -40 trims silence
    int trimPadMs = 100;
    int repeat = 1;
    int warmup = 1;
    bool suppressSymbols = false;
    bool noContext = true; // clean benchmark by default
    bool speedUp = false;  // whisper's 2x phase-vocoder speed-up
    bool verbose = false;
};

struct Wav {
    std::vector<float> samples;
    int sampleRate = 0;
    int channels = 0;
};

struct Clip {
    std::string id;
    std::string path;
    std::string reference;
    std::string language;
};

[[noreturn]] void die(const std::string & msg) {
    std::cerr << "error: " << msg << "\n";
    std::exit(2);
}

uint16_t rd16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

uint32_t rd32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool readFile(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    f.read(reinterpret_cast<char *>(out.data()), size);
    return static_cast<bool>(f) || f.eof();
}

Wav readWav(const std::string & path) {
    std::vector<uint8_t> bytes;
    if (!readFile(path, bytes)) die("cannot read wav: " + path);
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        die("not a RIFF/WAVE file: " + path);
    }

    int format = 0;
    int channels = 0;
    int sampleRate = 0;
    int bits = 0;
    const uint8_t * data = nullptr;
    size_t dataSize = 0;

    size_t off = 12;
    while (off + 8 <= bytes.size()) {
        const uint8_t * chunk = bytes.data() + off;
        const uint32_t chunkSize = rd32(chunk + 4);
        const uint8_t * body = chunk + 8;
        if (off + 8 + chunkSize > bytes.size()) break;

        if (std::memcmp(chunk, "fmt ", 4) == 0 && chunkSize >= 16) {
            format = rd16(body + 0);
            channels = rd16(body + 2);
            sampleRate = static_cast<int>(rd32(body + 4));
            bits = rd16(body + 14);
            if (format == 0xFFFE && chunkSize >= 40) {
                format = rd16(body + 24); // first two bytes of SubFormat GUID
            }
        } else if (std::memcmp(chunk, "data", 4) == 0) {
            data = body;
            dataSize = chunkSize;
        }
        off += 8 + chunkSize + (chunkSize & 1u);
    }

    if (!data || channels <= 0 || sampleRate <= 0 || bits <= 0) {
        die("wav is missing fmt/data chunks: " + path);
    }
    if (sampleRate != kSampleRate) {
        die("wav must be 16000 Hz (got " + std::to_string(sampleRate) + "): " + path);
    }
    if (format != 1 && format != 3) {
        die("unsupported wav format " + std::to_string(format) + ": " + path);
    }

    Wav wav;
    wav.sampleRate = sampleRate;
    wav.channels = channels;

    if (format == 1 && bits == 16) {
        const size_t frames = dataSize / (2 * static_cast<size_t>(channels));
        wav.samples.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < channels; ++c) {
                const auto * p = reinterpret_cast<const uint8_t *>(
                        data + (i * static_cast<size_t>(channels) + static_cast<size_t>(c)) * 2);
                const int16_t s = static_cast<int16_t>(rd16(p));
                acc += static_cast<float>(s) / 32767.0f;
            }
            wav.samples[i] = acc / static_cast<float>(channels);
        }
    } else if (format == 3 && bits == 32) {
        const size_t frames = dataSize / (4 * static_cast<size_t>(channels));
        wav.samples.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < channels; ++c) {
                const auto * p = data + (i * static_cast<size_t>(channels) + static_cast<size_t>(c)) * 4;
                float v = 0.0f;
                std::memcpy(&v, p, sizeof(float));
                acc += v;
            }
            wav.samples[i] = acc / static_cast<float>(channels);
        }
    } else {
        die("unsupported wav encoding format=" + std::to_string(format) +
            " bits=" + std::to_string(bits) + ": " + path);
    }

    return wav;
}

std::vector<Clip> readManifest(const std::string & path) {
    std::ifstream f(path);
    if (!f) die("cannot read manifest: " + path);
    std::vector<Clip> clips;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        // id <TAB> path <TAB> reference <TAB> language (last two optional)
        std::string id, wavPath, ref, lang;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) {
            id = std::to_string(clips.size());
            wavPath = line;
        } else {
            id = line.substr(0, t1);
            const size_t t2 = line.find('\t', t1 + 1);
            if (t2 == std::string::npos) {
                wavPath = line.substr(t1 + 1);
            } else {
                wavPath = line.substr(t1 + 1, t2 - t1 - 1);
                const size_t t3 = line.find('\t', t2 + 1);
                if (t3 == std::string::npos) {
                    ref = line.substr(t2 + 1);
                } else {
                    ref = line.substr(t2 + 1, t3 - t2 - 1);
                    lang = line.substr(t3 + 1);
                }
            }
        }
        clips.push_back({id, wavPath, ref, lang});
    }
    if (clips.empty()) die("manifest has no entries: " + path);
    return clips;
}

long readStatusKb(const char * key) {
    std::ifstream f("/proc/self/status");
    if (!f) return -1;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream is(line.substr(std::strlen(key)));
            long value = -1;
            is >> value;
            return value;
        }
    }
    return -1;
}

std::string jsonEscape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string joinSegments(whisper_context * ctx) {
    std::string output;
    const int n = whisper_full_n_segments(ctx);
    for (int i = 0; i < n; ++i) {
        std::string seg = whisper_full_get_segment_text(ctx, i);
        if (seg == " you" && i == n - 1) continue; // matches the JNI wrapper
        output += seg;
    }
    return output;
}

struct Stats {
    int segments = 0;
    int tokens = 0;
    double avgTokenP = 0.0;
    int language = -1;
};

Stats collectStats(whisper_context * ctx) {
    Stats s;
    s.segments = whisper_full_n_segments(ctx);
    s.language = whisper_full_lang_id(ctx);
    double sumP = 0.0;
    for (int i = 0; i < s.segments; ++i) {
        const int nt = whisper_full_n_tokens(ctx, i);
        for (int j = 0; j < nt; ++j) {
            sumP += whisper_full_get_token_p(ctx, i, j);
            ++s.tokens;
        }
    }
    if (s.tokens > 0) s.avgTokenP = sumP / s.tokens;
    return s;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int autoThreads() {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 2 || n > 16) n = 6; // same clamp as the JNI wrapper
    return static_cast<int>(n);
}

int appAudioCtx(size_t nSamples, int minCtx, int pad) {
    const int ctx = static_cast<int>(std::ceil(static_cast<double>(nSamples) / 320.0)) + pad;
    return std::max(minCtx, std::min(1500, ctx));
}

// Remove leading/trailing silence so the encoder does not waste context on it.
// Returns the new number of samples.  A 20 ms RMS window is used, which is
// robust against single-sample clicks.
size_t trimSilence(std::vector<float> & samples, double thresholdDb, int padMs) {
    if (samples.empty()) return 0;
    const float threshold = static_cast<float>(std::pow(10.0, thresholdDb / 20.0));
    const size_t window = kSampleRate / 50; // 20 ms
    const size_t nWindows = (samples.size() + window - 1) / window;

    size_t first = nWindows;
    size_t last = 0;
    for (size_t w = 0; w < nWindows; ++w) {
        const size_t begin = w * window;
        const size_t end = std::min(begin + window, samples.size());
        double sum = 0.0;
        for (size_t i = begin; i < end; ++i) sum += static_cast<double>(samples[i]) * samples[i];
        const double rms = std::sqrt(sum / static_cast<double>(end - begin));
        if (rms >= threshold) {
            if (first == nWindows) first = w;
            last = w;
        }
    }
    if (first == nWindows) return samples.size(); // all silence: leave it alone

    const size_t pad = static_cast<size_t>(kSampleRate) * static_cast<size_t>(padMs) / 1000;
    const size_t begin = std::max<size_t>(0, first * window > pad ? first * window - pad : 0);
    const size_t end = std::min(samples.size(), (last + 1) * window + pad);
    if (begin == 0 && end == samples.size()) return samples.size();

    std::vector<float> trimmed(samples.begin() + static_cast<long>(begin),
                               samples.begin() + static_cast<long>(end));
    samples.swap(trimmed);
    return samples.size();
}

std::string parseStringArg(int & i, int argc, char ** argv, const char * name) {
    if (i + 1 >= argc) die(std::string("missing value for ") + name);
    return argv[++i];
}

int parseIntArg(int & i, int argc, char ** argv, const char * name) {
    const std::string v = parseStringArg(i, argc, argv, name);
    try {
        return std::stoi(v);
    } catch (...) {
        die(std::string("invalid integer for ") + name + ": " + v);
    }
}

Options parseArgs(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") o.model = parseStringArg(i, argc, argv, "--model");
        else if (a == "--wav") o.wav = parseStringArg(i, argc, argv, "--wav");
        else if (a == "--manifest") o.manifest = parseStringArg(i, argc, argv, "--manifest");
        else if (a == "--language") o.language = parseStringArg(i, argc, argv, "--language");
        else if (a == "--prompt") o.prompt = parseStringArg(i, argc, argv, "--prompt");
        else if (a == "--glossary") o.glossaryFile = parseStringArg(i, argc, argv, "--glossary");
        else if (a == "--output") o.output = parseStringArg(i, argc, argv, "--output");
        else if (a == "--beam") o.beam = parseIntArg(i, argc, argv, "--beam");
        else if (a == "--best-of") o.bestOf = parseIntArg(i, argc, argv, "--best-of");
        else if (a == "--threads") o.threads = parseIntArg(i, argc, argv, "--threads");
        else if (a == "--max-tokens") o.maxTokens = parseIntArg(i, argc, argv, "--max-tokens");
        else if (a == "--repeat") o.repeat = parseIntArg(i, argc, argv, "--repeat");
        else if (a == "--warmup") o.warmup = parseIntArg(i, argc, argv, "--warmup");
        else if (a == "--audio-ctx") {
            const std::string v = parseStringArg(i, argc, argv, "--audio-ctx");
            if (v == "auto") o.audioCtx = -1;
            else if (v == "full") o.audioCtx = 0;
            else {
                try { o.audioCtx = std::stoi(v); }
                catch (...) { die("invalid --audio-ctx: " + v); }
            }
        }
        else if (a == "--min-audio-ctx") o.minAudioCtx = parseIntArg(i, argc, argv, "--min-audio-ctx");
        else if (a == "--audio-ctx-pad") o.audioCtxPad = parseIntArg(i, argc, argv, "--audio-ctx-pad");
        else if (a == "--trim-silence-db") {
            const std::string v = parseStringArg(i, argc, argv, "--trim-silence-db");
            try { o.trimThresholdDb = std::stod(v); }
            catch (...) { die("invalid --trim-silence-db: " + v); }
        }
        else if (a == "--trim-pad-ms") o.trimPadMs = parseIntArg(i, argc, argv, "--trim-pad-ms");
        else if (a == "--suppress-symbols") o.suppressSymbols = true;
        else if (a == "--speed-up") o.speedUp = true;
        else if (a == "--keep-context") o.noContext = false;
        else if (a == "--no-context") o.noContext = true;
        else if (a == "--verbose") o.verbose = true;
        else if (a == "-h" || a == "--help") {
            std::cout <<
                "usage: voice-input-harness --model PATH (--wav FILE | --manifest TSV) [options]\n"
                "  --language en|auto|per-clip force a language (default en; auto = detect;\n"
                "                            per-clip reads column 4 of the manifest)\n"
                "  --beam N                  0 = greedy, default 5 (app uses beam 5)\n"
                "  --best-of N               sampling best_of (default = beam)\n"
                "  --threads N               default = online CPUs clamped like the app\n"
                "  --audio-ctx auto|full|N   auto = app formula, full = model 1500, N = fixed\n"
                "  --min-audio-ctx N         app clamps the formula to 160; lower it here\n"
                "  --audio-ctx-pad N         app adds 32 frames; override the padding\n"
                "  --trim-silence-db N       trim leading/trailing silence below N dBFS\n"
                "  --trim-pad-ms N           samples of silence kept around speech (100)\n"
                "  --prompt TEXT             initial prompt / glossary\n"
                "  --glossary FILE           read initial prompt from FILE\n"
                "  --max-tokens N            default 256 (app value)\n"
                "  --suppress-symbols        app's DISALLOW_SYMBOLS setting\n"
                "  --speed-up                whisper's 2x phase-vocoder speed-up (lossy)\n"
                "  --keep-context            carry text context between clips (app default)\n"
                "  --repeat N                measured runs per clip (default 1)\n"
                "  --warmup N                discarded runs per clip (default 1)\n"
                "  --output FILE             write JSONL here instead of stdout\n"
                "  --verbose                 enable whisper's own logging/timings\n";
            std::exit(0);
        }
        else die("unknown argument: " + a);
    }
    if (o.model.empty()) die("--model is required");
    if (o.wav.empty() && o.manifest.empty()) die("--wav or --manifest is required");
    if (!o.wav.empty() && !o.manifest.empty()) die("use either --wav or --manifest");
    if (o.repeat < 1) die("--repeat must be >= 1");
    if (o.beam < 0) die("--beam must be >= 0");
    return o;
}

void logCallback(enum ggml_log_level level, const char * text, void * userData) {
    const bool verbose = userData && *static_cast<const bool *>(userData);
    if (verbose) {
        std::fputs(text, stderr);
        (void) level;
    }
}

} // namespace

int main(int argc, char ** argv) {
    const Options opt = parseArgs(argc, argv);

    std::string prompt = opt.prompt;
    if (!opt.glossaryFile.empty()) {
        std::ifstream f(opt.glossaryFile);
        if (!f) die("cannot read glossary: " + opt.glossaryFile);
        std::ostringstream ss;
        ss << f.rdbuf();
        prompt = ss.str();
    }
    if (!prompt.empty()) {
        prompt = "(Glossary: " + prompt + ")";
    }

    std::vector<Clip> clips;
    if (!opt.manifest.empty()) clips = readManifest(opt.manifest);
    else clips.push_back({"single", opt.wav, "", ""});

    bool verboseLogging = opt.verbose;
    whisper_log_set(logCallback, &verboseLogging);

    const long rssBefore = readStatusKb("VmRSS:");

    const auto loadStart = std::chrono::steady_clock::now();
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    whisper_context * ctx = whisper_init_from_file_with_params(opt.model.c_str(), cparams);
    const auto loadEnd = std::chrono::steady_clock::now();
    if (!ctx) die("failed to load model: " + opt.model);
    const double loadMs = std::chrono::duration<double, std::milli>(loadEnd - loadStart).count();
    const long rssAfterLoad = readStatusKb("VmRSS:");

    std::ofstream fileOut;
    std::ostream * out = &std::cout;
    if (!opt.output.empty()) {
        fileOut.open(opt.output, std::ios::trunc);
        if (!fileOut) die("cannot open output: " + opt.output);
        out = &fileOut;
    }

    const int threads = opt.threads > 0 ? opt.threads : autoThreads();

    for (const Clip & clip : clips) {
        Wav wav = readWav(clip.path);
        const double originalDuration = static_cast<double>(wav.samples.size()) / kSampleRate;
        if (opt.trimThresholdDb < 0.0) {
            trimSilence(wav.samples, opt.trimThresholdDb, opt.trimPadMs);
        }

        whisper_full_params wparams = whisper_full_default_params(
                opt.beam > 0 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);

        // --- parameters copied from org_futo_voiceinput_WhisperGGML.cpp ---
        wparams.print_progress = false;
        wparams.print_realtime = false;
        wparams.print_special = false;
        wparams.print_timestamps = false;
        wparams.max_tokens = opt.maxTokens;
        wparams.n_threads = threads;
        wparams.temperature_inc = 0.0f;
        wparams.suppress_blank = false;
#ifdef HARNESS_NEW_WHISPER
        wparams.suppress_nst = opt.suppressSymbols;
#else
        wparams.suppress_non_speech_tokens = opt.suppressSymbols;
        wparams.speed_up = opt.speedUp;
#endif
        wparams.no_timestamps = wav.samples.size() < static_cast<size_t>(kSampleRate) * 25;
        wparams.no_context = opt.noContext;

        const int audioCtx = opt.audioCtx < 0
                ? appAudioCtx(wav.samples.size(), opt.minAudioCtx, opt.audioCtxPad)
                : opt.audioCtx;
        wparams.audio_ctx = audioCtx;

        if (opt.beam == 0) {
            wparams.greedy.best_of = opt.bestOf > 0 ? opt.bestOf : 1;
        } else {
            wparams.beam_search.beam_size = opt.beam;
            wparams.greedy.best_of = opt.bestOf > 0 ? opt.bestOf : opt.beam;
        }

        if (opt.language == "auto") {
            wparams.language = nullptr;
        } else if (opt.language == "per-clip") {
            wparams.language = clip.language.empty() ? nullptr : clip.language.c_str();
        } else {
            wparams.language = opt.language.c_str();
        }
        wparams.initial_prompt = prompt.empty() ? "" : prompt.c_str();

        // ---------------------------------------------------------------

        std::vector<double> runMs;
        std::string text;
        Stats stats;

        const int totalRuns = opt.warmup + opt.repeat;
        for (int run = 0; run < totalRuns; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const int rc = whisper_full(ctx, wparams, wav.samples.data(),
                                        static_cast<int>(wav.samples.size()));
            const auto end = std::chrono::steady_clock::now();
            if (rc != 0) {
                std::cerr << "warning: whisper_full failed for " << clip.path
                          << " rc=" << rc << "\n";
                break;
            }
            const double ms = std::chrono::duration<double, std::milli>(end - start).count();
            if (run >= opt.warmup) {
                runMs.push_back(ms);
                text = joinSegments(ctx);
                stats = collectStats(ctx);
            }
        }

        const double duration = static_cast<double>(wav.samples.size()) / kSampleRate;
        const double medMs = median(runMs);
        const long peak = readStatusKb("VmHWM:");
        const long rss = readStatusKb("VmRSS:");

        const std::string detectedLanguage =
                stats.language >= 0 ? whisper_lang_str(stats.language)
                                    : (opt.language == "auto" ? ""
                                       : (opt.language == "per-clip" ? clip.language : opt.language));

        *out << "{"
             << "\"id\":\"" << jsonEscape(clip.id) << "\","
             << "\"wav\":\"" << jsonEscape(clip.path) << "\","
             << "\"reference\":\"" << jsonEscape(clip.reference) << "\","
             << "\"text\":\"" << jsonEscape(text) << "\","
             << "\"duration_s\":" << duration << ","
             << "\"orig_duration_s\":" << originalDuration << ","
             << "\"audio_ctx\":" << audioCtx << ","
             << "\"threads\":" << threads << ","
             << "\"trim_db\":" << opt.trimThresholdDb << ","
             << "\"beam\":" << opt.beam << ","
             << "\"run_ms\":[";
        for (size_t i = 0; i < runMs.size(); ++i) {
            if (i) *out << ",";
            *out << runMs[i];
        }
        *out << "],"
             << "\"median_ms\":" << medMs << ","
             << "\"rtf\":" << (duration > 0 ? medMs / (duration * 1000.0) : 0.0) << ","
             << "\"segments\":" << stats.segments << ","
             << "\"tokens\":" << stats.tokens << ","
             << "\"avg_token_p\":" << stats.avgTokenP << ","
             << "\"language\":\"" << detectedLanguage << "\","
             << "\"load_ms\":" << loadMs << ","
             << "\"rss_before_kb\":" << rssBefore << ","
             << "\"rss_after_load_kb\":" << rssAfterLoad << ","
             << "\"rss_kb\":" << rss << ","
             << "\"peak_rss_kb\":" << peak << "}";
        *out << "\n";
        out->flush();
    }

    whisper_free(ctx);
    return 0;
}
