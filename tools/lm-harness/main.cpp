// Host harness for the keyboard's transformer language model.
//
// Two evaluation modes:
//   nwp  (default) - reproduces the app's next-word path: BOS + trimmed context
//                    + <XBC>, then teacher-forces the real next word. Reports
//                    word accuracy and the latency of that decode.
//   ppl            - plain token perplexity over packed windows, useful for
//                    comparing quantizations against each other.
//
// It links native/jni/src/ggml unchanged, so the model, tokenizer, prompt
// tokens and kernels are the ones in the APK. Context trimming mirrors
// LanguageModel.kt's safeguardContext().

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml/LanguageModel.h"

namespace {

constexpr int kBosToken = 1;
constexpr int kMaxContextChars = 70;
constexpr int kMaxContextSpaces = 16;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
}

struct Options {
    std::string modelPath;
    std::string textPath;
    std::string jsonPath;
    std::string mode = "nwp";
    std::string trainTextPath;
    int window = 480;
    int threads = 1;
    int benchIters = 16;
    int limitWords = 0;
    int contextChars = 70;
    int contextSpaces = 16;
    int debug = 0;
    bool bench = true;
};

void usage() {
    std::fprintf(stderr,
            "usage: lm-harness --model <model.gguf> --text <corpus.txt>\n"
            "                  [--mode nwp|ppl] [--window 480] [--threads 1]\n"
            "                  [--limit-words N] [--bench-iters 16]\n"
            "                  [--json out.json] [--no-bench]\n");
}

bool parseArgs(int argc, char **argv, Options &opts) {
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
            if (v == nullptr) return false;
            opts.modelPath = v;
        } else if (arg == "--text") {
            const char *v = next("--text");
            if (v == nullptr) return false;
            opts.textPath = v;
        } else if (arg == "--json") {
            const char *v = next("--json");
            if (v == nullptr) return false;
            opts.jsonPath = v;
        } else if (arg == "--train-text") {
            const char *v = next("--train-text");
            if (v == nullptr) return false;
            opts.trainTextPath = v;
        } else if (arg == "--mode") {
            const char *v = next("--mode");
            if (v == nullptr) return false;
            opts.mode = v;
        } else if (arg == "--window") {
            const char *v = next("--window");
            if (v == nullptr) return false;
            opts.window = std::atoi(v);
        } else if (arg == "--threads") {
            const char *v = next("--threads");
            if (v == nullptr) return false;
            opts.threads = std::atoi(v);
        } else if (arg == "--bench-iters") {
            const char *v = next("--bench-iters");
            if (v == nullptr) return false;
            opts.benchIters = std::atoi(v);
        } else if (arg == "--context-chars") {
            const char *v = next("--context-chars");
            if (v == nullptr) return false;
            opts.contextChars = std::atoi(v);
        } else if (arg == "--context-spaces") {
            const char *v = next("--context-spaces");
            if (v == nullptr) return false;
            opts.contextSpaces = std::atoi(v);
        } else if (arg == "--debug") {
            const char *v = next("--debug");
            if (v == nullptr) return false;
            opts.debug = std::atoi(v);
        } else if (arg == "--limit-words") {
            const char *v = next("--limit-words");
            if (v == nullptr) return false;
            opts.limitWords = std::atoi(v);
        } else if (arg == "--no-bench") {
            opts.bench = false;
        } else if (arg == "-h" || arg == "--help") {
            usage();
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            usage();
            return false;
        }
    }
    if (opts.mode == "fuse" && opts.trainTextPath.empty()) {
        std::fprintf(stderr, "--mode fuse needs --train-text\n");
        return false;
    }
    if (opts.modelPath.empty() || opts.textPath.empty()) {
        usage();
        return false;
    }
    if (opts.mode != "nwp" && opts.mode != "ppl" && opts.mode != "fuse") {
        std::fprintf(stderr, "--mode must be nwp, ppl or fuse\n");
        return false;
    }
    if (opts.window < 16 || opts.window > 511) {
        std::fprintf(stderr, "--window must be in [16, 511] (n_ctx is 512)\n");
        return false;
    }
    if (opts.threads < 1 || opts.threads > 32) {
        std::fprintf(stderr, "--threads must be in [1, 32]\n");
        return false;
    }
    return true;
}

std::string readFile(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string trim(const std::string &s) {
    size_t begin = 0;
    while (begin < s.size() && std::isspace((unsigned char) s[begin])) begin++;
    size_t end = s.size();
    while (end > begin && std::isspace((unsigned char) s[end - 1])) end--;
    return s.substr(begin, end - begin);
}

// Collapse all whitespace (including newlines) to single spaces.
std::string normalize(const std::string &in) {
    std::string out;
    out.reserve(in.size());
    bool pendingSpace = false;
    for (char c : in) {
        const bool isSpace = c == ' ' || c == '\t' || c == '\r' || c == '\n';
        if (isSpace) {
            pendingSpace = !out.empty();
            continue;
        }
        if (pendingSpace) {
            out.push_back(' ');
            pendingSpace = false;
        }
        out.push_back(c);
    }
    return out;
}

std::vector<std::string> splitWords(const std::string &text) {
    std::vector<std::string> words;
    std::string current;
    for (char c : text) {
        if (c == ' ') {
            if (!current.empty()) words.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty()) words.push_back(current);
    return words;
}

// Mirrors LanguageModel.kt: cap at 70 chars / 16 spaces, prefer the current
// sentence, then the last clause, then the last five words.
std::string safeguardContext(std::string context, int maxChars = kMaxContextChars,
                             int maxSpaces = kMaxContextSpaces) {
    auto tooLong = [maxChars, maxSpaces](const std::string &s) {
        return s.size() > (size_t) maxChars ||
               (int) std::count(s.begin(), s.end(), ' ') > maxSpaces;
    };
    if (tooLong(context)) {
        const size_t v = context.find_last_of(".!?");
        if (v != std::string::npos) {
            context = trim(context.substr(v + 1));
        }
    }
    while (tooLong(context)) {
        const size_t comma = context.find(',');
        if (comma == std::string::npos) break;
        context = trim(context.substr(comma + 1));
    }
    if (tooLong(context)) {
        const std::vector<std::string> parts = splitWords(context);
        if ((int) parts.size() > 5) {
            context.clear();
            for (size_t i = parts.size() - 5; i < parts.size(); i++) {
                if (!context.empty()) context.push_back(' ');
                context += parts[i];
            }
        }
    }
    if (context.size() > 144) {
        context.clear();
    }
    return context;
}

bool isWordStart(const char *piece) {
    return piece != nullptr && piece[0] == '\xe2' && piece[1] == '\x96' && piece[2] == '\x81';
}

// Tokens the app masks out before sampling (transform_logits): anything
// containing a symbol, plus the "-▁" piece. Special tokens such as <XBU> and
// <CHAR_A> contain '<' and are therefore excluded as well.
std::vector<uint8_t> buildVocabMask(LanguageModel &lm, int nVocab) {
    static const char *blacklist = ".!@#$%^&*()_=?/,\\][{};:\"><+`~|\r\n\t\x0b\x0c";
    std::vector<uint8_t> allowed(nVocab, 1);
    const int dashSpace = lm.tokenToId("-\xe2\x96\x81");
    for (int i = 0; i < nVocab; i++) {
        if (i == dashSpace) {
            allowed[i] = 0;
            continue;
        }
        const char *token = lm.getToken(i);
        if (token == nullptr) {
            allowed[i] = 0;
            continue;
        }
        for (const char *c = token; *c != '\0'; c++) {
            if (std::strchr(blacklist, *c) != nullptr) {
                allowed[i] = 0;
                break;
            }
        }
    }
    return allowed;
}

// NLL and in-top-k for one target given the row that predicts it. Only allowed
// tokens participate, matching the app's masked sampling distribution.
int scoreToken(const float *row, int nVocab, const std::vector<uint8_t> &allowed, int target,
               double &nll, bool &inTop1, bool &inTop5) {
    float maxLogit = -INFINITY;
    for (int v = 0; v < nVocab; v++) {
        if (allowed[v] && row[v] > maxLogit) maxLogit = row[v];
    }
    double sum = 0.0;
    for (int v = 0; v < nVocab; v++) {
        if (allowed[v]) sum += std::exp((double) (row[v] - maxLogit));
    }
    nll = (maxLogit + std::log(sum)) - row[target];

    std::vector<int> idx;
    idx.reserve(64);
    for (int v = 0; v < nVocab; v++) {
        if (allowed[v]) idx.push_back(v);
    }
    const int kk = std::min<int>(5, (int) idx.size());
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&](int a, int b) { return row[a] > row[b]; });
    inTop1 = idx[0] == target;
    inTop5 = false;
    for (int i = 0; i < kk; i++) {
        if (idx[i] == target) {
            inTop5 = true;
            break;
        }
    }

    // Rank among allowed tokens (0 = best), for reranking analysis.
    int rank = 0;
    for (int v = 0; v < nVocab; v++) {
        if (allowed[v] && row[v] > row[target]) rank++;
    }
    return rank;
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t idx =
            (size_t) std::min<double>((double) (values.size() - 1), p * (double) (values.size() - 1));
    return values[idx];
}

struct TokenMetrics {
    int tokens = 0;
    double nllSum = 0.0;
    int top1 = 0;
    int top5 = 0;
};

struct WordMetrics {
    int words = 0;
    int top1 = 0;
    int top5 = 0;
    double nllSum = 0.0;
    int nllTokens = 0;
    int skipped = 0;
    int top10 = 0;
    int top20 = 0;
    std::vector<int> ranks;
    std::vector<double> decodeMs;
};

// Decode a batch of tokens with all logits enabled.
bool decodeAll(llama_context *ctx, const std::vector<int> &tokens, int posStart) {
    llama_kv_cache_seq_rm(ctx, 0, 0, -1);
    llama_batch batch = llama_batch_init((int) tokens.size(), 0, 1);
    batch.n_tokens = (int) tokens.size();
    for (int i = 0; i < batch.n_tokens; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = posStart + i;
        batch.seq_id[i][0] = 0;
        batch.n_seq_id[i] = 1;
        batch.logits[i] = 1;
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

int runNwp(LanguageModel &lm, llama_context *ctx, int nVocab,
           const std::vector<uint8_t> &allowed, const std::vector<std::string> &words,
           const Options &opts, WordMetrics &metrics) {
    std::string context;
    int evaluated = 0;

    for (size_t i = 0; i + 1 < words.size(); i++) {
        // The context must include the word we are predicting from.
        context = safeguardContext(context.empty() ? words[i] : context + " " + words[i],
                                   opts.contextChars, opts.contextSpaces);

        const std::string &target = words[i + 1];
        // Tokens end with an inverted space, so a word is "word\xe2\x96\x81".
        const std::vector<int> targetTokens = lm.tokenize(target + " ");
        if (targetTokens.empty() || targetTokens[0] < 0 || targetTokens[0] >= nVocab ||
            !allowed[targetTokens[0]]) {
            metrics.skipped++;
            continue;
        }

        std::vector<int> tokens;
        tokens.push_back(kBosToken);
        if (!context.empty()) {
            const std::vector<int> promptTokens = lm.tokenize(context + " ");
            tokens.insert(tokens.end(), promptTokens.begin(), promptTokens.end());
        }
        const int promptLen = (int) tokens.size();
        tokens.insert(tokens.end(), targetTokens.begin(), targetTokens.end());

        if ((int) tokens.size() > opts.window) {
            context.clear();
            continue;
        }

        const int64_t t0 = now_us();
        if (!decodeAll(ctx, tokens, 0)) {
            return -1;
        }
        metrics.decodeMs.push_back((double) (now_us() - t0) / 1000.0);

        const float *logits = llama_get_logits(ctx);
        for (size_t j = 0; j < targetTokens.size(); j++) {
            const float *row = logits + (size_t) (promptLen - 1 + j) * nVocab;
            double nll = 0.0;
            bool inTop1 = false;
            bool inTop5 = false;
            const int rank =
                    scoreToken(row, nVocab, allowed, targetTokens[j], nll, inTop1, inTop5);
            metrics.nllSum += nll;
            metrics.nllTokens++;
            if (j == 0) {
                metrics.words++;
                if (inTop1) metrics.top1++;
                if (inTop5) metrics.top5++;
                if (rank < 10) metrics.top10++;
                if (rank < 20) metrics.top20++;
                metrics.ranks.push_back(rank);
            }
        }

        if (opts.debug > 0 && evaluated < opts.debug) {
            const float *head = logits + (size_t) (promptLen - 1) * nVocab;
            std::vector<int> idx;
            for (int v = 0; v < nVocab; v++) {
                if (allowed[v]) idx.push_back(v);
            }
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int a, int b) { return head[a] > head[b]; });
            std::string preds;
            for (int k = 0; k < 5; k++) {
                preds += " [";
                preds += lm.getToken(idx[k]) ? lm.getToken(idx[k]) : "?";
                preds += "]";
            }
            double debugNll = 0.0;
            bool d1 = false;
            bool d5 = false;
            scoreToken(head, nVocab, allowed, targetTokens[0], debugNll, d1, d5);
            std::fprintf(stderr,
                         "DEBUG prompt=\"%s\" target=\"%s\" tok(%zu)=%s nll=%.2f d1=%d d5=%d top5=%s\n",
                         context.c_str(), target.c_str(), targetTokens.size(),
                         lm.decode({targetTokens[0]}).c_str(), debugNll, (int) d1, (int) d5,
                         preds.c_str());
        }

        evaluated++;
        if (opts.limitWords > 0 && evaluated >= opts.limitWords) break;
    }
    return evaluated;
}


// ---------------------------------------------------------------- fusion test
//
// Approximates the keyboard's two suggestion sources: a word n-gram (standing in
// for the dictionary) and the transformer. Compares "LM first" (what the app
// does today) with dictionary-first and reciprocal-rank fusion.

struct WordModel {
    std::unordered_map<std::string, int> uni;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> bi;
    std::unordered_map<std::string, int> prevTotal;
    std::vector<std::pair<std::string, int>> topUni;
    int total = 0;
};

WordModel buildWordModel(const std::string &text) {
    WordModel model;
    const std::vector<std::string> words = splitWords(normalize(text));
    std::string prev;
    for (std::string word : words) {
        std::transform(word.begin(), word.end(), word.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        model.uni[word]++;
        model.total++;
        if (!prev.empty()) {
            model.bi[prev][word]++;
            model.prevTotal[prev]++;
        }
        prev = word;
    }
    model.topUni.assign(model.uni.begin(), model.uni.end());
    std::sort(model.topUni.begin(), model.topUni.end(),
              [](const auto &a, const auto &b) { return a.second > b.second; });
    return model;
}

double uniLogProb(const WordModel &model, const std::string &word, double vocab) {
    auto it = model.uni.find(word);
    const double count = it == model.uni.end() ? 0.0 : (double) it->second;
    return std::log((count + 0.1) / ((double) model.total + 0.1 * vocab));
}

double bigramLogProb(const WordModel &model, const std::string &prev, const std::string &word,
                     double vocab) {
    const double backoff = uniLogProb(model, word, vocab);
    auto p = model.prevTotal.find(prev);
    if (p == model.prevTotal.end()) return backoff;
    double count = 0.0;
    auto it = model.bi.find(prev);
    if (it != model.bi.end()) {
        auto w = it->second.find(word);
        if (w != it->second.end()) count = (double) w->second;
    }
    const double pBi = (count + 0.4) / ((double) p->second + 0.4 * vocab);
    return std::log(0.7 * pBi + 0.3 * std::exp(backoff));
}

struct FuseMetrics {
    int words = 0;
    int covered = 0;
    int top1[4] = {0, 0, 0, 0};
    int top5[4] = {0, 0, 0, 0};
};

// schemes: 0 = LM only, 1 = dictionary only, 2 = RRF w=0.5, 3 = RRF w=1.0
int runFuse(LanguageModel &lm, llama_context *ctx, int nVocab,
            const std::vector<uint8_t> &allowed, const std::vector<std::string> &words,
            const WordModel &model, const Options &opts, FuseMetrics &metrics) {
    const double vocab = (double) std::max<size_t>(1, model.uni.size());
    std::string context;
    int evaluated = 0;

    for (size_t i = 0; i + 1 < words.size(); i++) {
        context = safeguardContext(context.empty() ? words[i] : context + " " + words[i],
                                   opts.contextChars, opts.contextSpaces);

        std::string target = words[i + 1];
        std::transform(target.begin(), target.end(), target.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        const std::vector<int> targetTokens = lm.tokenize(target + " ");
        if (targetTokens.size() != 1) continue;
        if (targetTokens[0] < 0 || targetTokens[0] >= nVocab || !allowed[targetTokens[0]]) continue;

        std::vector<int> tokens;
        tokens.push_back(kBosToken);
        if (!context.empty()) {
            const std::vector<int> promptTokens = lm.tokenize(context + " ");
            tokens.insert(tokens.end(), promptTokens.begin(), promptTokens.end());
        }
        const int promptLen = (int) tokens.size();
        tokens.insert(tokens.end(), targetTokens.begin(), targetTokens.end());
        if ((int) tokens.size() > opts.window) {
            context.clear();
            continue;
        }
        if (!decodeAll(ctx, tokens, 0)) return -1;
        const float *row = llama_get_logits(ctx) + (size_t) (promptLen - 1) * nVocab;

        // Candidate list: bigram and unigram leaders for this context.
        std::vector<std::string> candidates;
        auto addCandidate = [&](const std::string &w) {
            if (w.empty()) return;
            if (std::find(candidates.begin(), candidates.end(), w) != candidates.end()) return;
            const std::vector<int> t = lm.tokenize(w + " ");
            if (t.size() != 1 || t[0] < 0 || t[0] >= nVocab || !allowed[t[0]]) return;
            candidates.push_back(w);
        };

        std::string prev = words[i];
        std::transform(prev.begin(), prev.end(), prev.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        auto bi = model.bi.find(prev);
        if (bi != model.bi.end()) {
            std::vector<std::pair<std::string, int>> sorted(bi->second.begin(), bi->second.end());
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto &a, const auto &b) { return a.second > b.second; });
            for (size_t k = 0; k < sorted.size() && k < 20; k++) addCandidate(sorted[k].first);
        }
        for (size_t k = 0; k < model.topUni.size() && k < 20; k++) {
            addCandidate(model.topUni[k].first);
        }

        const auto targetIt = std::find(candidates.begin(), candidates.end(), target);
        if (targetIt == candidates.end()) continue;  // not in the list: exclude
        metrics.covered++;
        metrics.words++;

        const size_t n = candidates.size();
        std::vector<double> lmScore(n, 0.0), dictScore(n, 0.0);
        double lmMax = -INFINITY;
        for (size_t c = 0; c < n; c++) {
            const std::vector<int> t = lm.tokenize(candidates[c] + " ");
            lmScore[c] = row[t[0]];
            lmMax = std::max(lmMax, lmScore[c]);
            dictScore[c] = bigramLogProb(model, prev, candidates[c], vocab);
        }

        std::vector<int> lmOrder(n), dictOrder(n);
        std::iota(lmOrder.begin(), lmOrder.end(), 0);
        std::iota(dictOrder.begin(), dictOrder.end(), 0);
        std::sort(lmOrder.begin(), lmOrder.end(),
                  [&](int a, int b) { return lmScore[a] > lmScore[b]; });
        std::sort(dictOrder.begin(), dictOrder.end(),
                  [&](int a, int b) { return dictScore[a] > dictScore[b]; });

        std::vector<int> rankLm(n), rankDict(n);
        for (size_t r = 0; r < n; r++) {
            rankLm[lmOrder[r]] = (int) r;
            rankDict[dictOrder[r]] = (int) r;
        }

        const int targetIdx = (int) (targetIt - candidates.begin());
        const double weights[2] = {0.5, 1.0};
        for (int scheme = 0; scheme < 4; scheme++) {
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            if (scheme == 0) {
                order = lmOrder;
            } else if (scheme == 1) {
                order = dictOrder;
            } else {
                const double w = weights[scheme - 2];
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    const double sa = 1.0 / (10.0 + rankLm[a]) + w / (10.0 + rankDict[a]);
                    const double sb = 1.0 / (10.0 + rankLm[b]) + w / (10.0 + rankDict[b]);
                    return sa > sb;
                });
            }
            int rank = 0;
            for (size_t r = 0; r < n; r++) {
                if (order[r] == targetIdx) {
                    rank = (int) r;
                    break;
                }
            }
            if (rank == 0) metrics.top1[scheme]++;
            if (rank < 5) metrics.top5[scheme]++;
        }

        evaluated++;
        if (opts.limitWords > 0 && evaluated >= opts.limitWords) break;
    }
    return evaluated;
}

int runPpl(LanguageModel &lm, llama_context *ctx, int nVocab,
           const std::vector<uint8_t> &allowed, const std::string &text, const Options &opts,
           TokenMetrics &metrics, double &seconds) {
    std::vector<int> all = lm.tokenize(text);
    if (all.empty()) return 0;

    std::vector<std::vector<int>> windows;
    std::vector<int> current{kBosToken};
    for (int token : all) {
        current.push_back(token);
        if ((int) current.size() >= opts.window) {
            windows.push_back(current);
            current.assign(1, kBosToken);
        }
    }
    if (current.size() > 1) windows.push_back(current);

    const int64_t start = now_us();
    for (const std::vector<int> &window : windows) {
        if (!decodeAll(ctx, window, 0)) return -1;
        const float *logits = llama_get_logits(ctx);
        for (int i = 0; i + 1 < (int) window.size(); i++) {
            const float *row = logits + (size_t) i * nVocab;
            double nll = 0.0;
            bool inTop1 = false;
            bool inTop5 = false;
            scoreToken(row, nVocab, allowed, window[i + 1], nll, inTop1, inTop5);
            metrics.tokens++;
            metrics.nllSum += nll;
            if (isWordStart(lm.getToken(window[i + 1]))) {
                if (inTop1) metrics.top1++;
                if (inTop5) metrics.top5++;
            }
        }
    }
    seconds += (double) (now_us() - start) / 1e6;
    return (int) windows.size();
}

struct BenchResult {
    double prefillMs = 0.0;
    int prefillTokens = 0;
    std::vector<double> stepMs;
    std::vector<double> keystrokeMs;
    std::vector<double> sampleStepMs;
};

BenchResult benchmark(LanguageModel &lm, const std::vector<int> &tokens, int threads,
                      int iters, int window, int xbc) {
    BenchResult out;
    llama_model *model = lm.model();
    const int nEmbd = llama_n_embd(model);

    llama_context_params params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 64;       // same as the app
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.logits_all = false; // the app only needs the last token's logits
    llama_context *ctx = llama_new_context_with_model(model, params);
    if (ctx == nullptr) return out;

    const int prefillN = std::min(window, (int) tokens.size());
    llama_batch batch = llama_batch_init(64, 0, 1);
    const int64_t start = now_us();
    bool ok = true;
    for (int offset = 0; offset < prefillN && ok; offset += 64) {
        const int n = std::min(64, prefillN - offset);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            batch.token[i] = tokens[offset + i];
            batch.pos[i] = offset + i;
            batch.seq_id[i][0] = 0;
            batch.n_seq_id[i] = 1;
            batch.logits[i] = (int8_t) (offset + i == prefillN - 1);
        }
        ok = llama_decode(ctx, batch) == 0;
    }
    if (ok) {
        out.prefillMs = (double) (now_us() - start) / 1000.0;
        out.prefillTokens = prefillN;
    }

    // Production path: one token per decode.
    llama_batch one = llama_batch_init(1, 0, 1);
    one.n_tokens = 1;
    one.seq_id[0][0] = 0;
    one.n_seq_id[0] = 1;
    one.logits[0] = 1;

    int pos = prefillN;
    for (int i = 0; i < iters && pos < 511; i++) {
        one.token[0] = tokens[(prefillN + i) % tokens.size()];
        one.pos[0] = pos++;
        const int64_t t0 = now_us();
        if (llama_decode(ctx, one) != 0) break;
        out.stepMs.push_back((double) (now_us() - t0) / 1000.0);
    }

    // Keystroke path: one mixed character embedding, then a forced <XBC>.
    // The app decodes each typed character's embedding separately and caches the
    // previous ones, so a keystroke is two single-token decodes.
    // Start from an empty cache so the keystroke loop always fits.
    llama_kv_cache_seq_rm(ctx, 0, 0, -1);
    pos = 0;
    if (iters * 2 + 8 < 511) {
        std::vector<float> mix(nEmbd, 0.0f);
        if (!lm.adapter->encoder_weight.empty()) {
            for (int i = 0; i < nEmbd; i++) {
                mix[i] = lm.adapter->encoder_bias[i] +
                         0.5f * lm.adapter->encoder_weight[i * 2] +
                         0.5f * lm.adapter->encoder_weight[i * 2 + 1];
            }
        } else {
            // No coordinate encoder: models without that feature mix character
            // token embeddings instead.
            const int charA = lm.tokenToId("<CHAR_A>");
            if (charA <= 0 || !lm.adapter->getTokenEmbedding(charA, mix.data())) {
                mix.assign(nEmbd, 0.0f);
            }
        }

        llama_batch embd = llama_batch_init(1, nEmbd, 1);
        embd.n_tokens = 1;
        embd.seq_id[0][0] = 0;
        embd.n_seq_id[0] = 1;
        embd.logits[0] = 0;
        std::memcpy(embd.embd, mix.data(), sizeof(float) * nEmbd);

        for (int i = 0; i < iters; i++) {
            const int64_t t0 = now_us();
            embd.pos[0] = pos++;
            const bool okEmbd = llama_decode(ctx, embd) == 0;
            one.token[0] = xbc;
            one.pos[0] = pos++;
            const bool okXbc = okEmbd && llama_decode(ctx, one) == 0;
            if (!okXbc) break;
            out.keystrokeMs.push_back((double) (now_us() - t0) / 1000.0);
        }
        llama_batch_free(embd);
    }

    // Word generation: Sample() decodes three candidate sequences per step.
    llama_kv_cache_seq_rm(ctx, 0, 0, -1);
    pos = 0;
    llama_batch three = llama_batch_init(4, 0, 4);
    for (int i = 0; i < 4; i++) {
        three.seq_id[i][0] = (llama_seq_id) i;
        three.n_seq_id[i] = 1;
        three.logits[i] = 1;
    }
    for (int i = 0; i < iters && pos + 8 < 511; i++) {
        three.n_tokens = 3;
        for (int k = 0; k < 3; k++) {
            three.token[k] = tokens[(i * 3 + k) % tokens.size()];
            three.pos[k] = pos;
        }
        pos++;
        const int64_t t0 = now_us();
        if (llama_decode(ctx, three) != 0) break;
        out.sampleStepMs.push_back((double) (now_us() - t0) / 1000.0);
    }
    llama_batch_free(three);

    llama_batch_free(one);
    llama_batch_free(batch);
    llama_free(ctx);
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    Options opts;
    if (!parseArgs(argc, argv, opts)) return 1;

    std::unique_ptr<LanguageModel> lm(LlamaAdapter::createLanguageModel(opts.modelPath));
    if (lm == nullptr || lm->adapter == nullptr || lm->model() == nullptr) {
        std::fprintf(stderr, "failed to load model: %s\n", opts.modelPath.c_str());
        return 1;
    }

    llama_model *model = lm->model();
    const int nVocab = llama_n_vocab(model);
    const int xbcToken = lm->tokenToId("<XBC>");
    const int xbuToken = lm->tokenToId("<XBU>");
    if (xbcToken <= 0 || xbuToken <= 0) {
        std::fprintf(stderr, "model has no <XBC> token; not a keyboard LM\n");
        return 1;
    }

    std::fprintf(stderr, "model: %s\n", lm->adapter->metadata.name.c_str());
    std::fprintf(stderr, "vocab: %d, embd: %d, <XBC>: %d, <XBU>: %d\n", nVocab,
                 llama_n_embd(model), xbcToken, xbuToken);

    const std::vector<uint8_t> allowed = buildVocabMask(*lm, nVocab);
    // The app also masks the bare space token when sampling the first token of a
    // prediction (transform_logits: is_first_token -> SPACE = -999).
    std::vector<uint8_t> allowedFirst = allowed;
    const int spaceToken = lm->tokenToId("\xe2\x96\x81");
    if (spaceToken > 0) allowedFirst[spaceToken] = 0;

    const std::string text = normalize(readFile(opts.textPath));
    if (text.empty()) return 1;

    // Evaluation context: logits for every position, large batch.
    llama_context_params evalParams = llama_context_default_params();
    evalParams.n_ctx = 512;
    evalParams.n_batch = opts.window;
    evalParams.n_threads = opts.threads;
    evalParams.n_threads_batch = opts.threads;
    evalParams.logits_all = true;
    llama_context *evalCtx = llama_new_context_with_model(model, evalParams);
    if (evalCtx == nullptr) {
        std::fprintf(stderr, "failed to create evaluation context\n");
        return 1;
    }

    WordMetrics wordMetrics;
    TokenMetrics tokenMetrics;
    double evalSeconds = 0.0;
    int units = 0;
    const std::string label = opts.mode == "nwp" ? "next-word (production prompt)"
            : opts.mode == "fuse" ? "fusion comparison" : "token perplexity";

    FuseMetrics fuseMetrics;
    if (opts.mode == "fuse") {
        const std::string trainText = readFile(opts.trainTextPath);
        if (trainText.empty()) return 1;
        const WordModel wordModel = buildWordModel(trainText);
        std::fprintf(stderr, "ngram model: %zu words, %zu types\n", (size_t) wordModel.total,
                     wordModel.uni.size());
        const std::vector<std::string> words = splitWords(text);
        units = runFuse(*lm, evalCtx, nVocab, allowed, words, wordModel, opts, fuseMetrics);
        if (units < 0) {
            std::fprintf(stderr, "evaluation decode failed\n");
            return 1;
        }
    } else if (opts.mode == "nwp") {
        const std::vector<std::string> words = splitWords(text);
        units = runNwp(*lm, evalCtx, nVocab, allowedFirst, words, opts, wordMetrics);
        if (units < 0) {
            std::fprintf(stderr, "evaluation decode failed\n");
            return 1;
        }
        evalSeconds = std::accumulate(wordMetrics.decodeMs.begin(), wordMetrics.decodeMs.end(),
                                      0.0) / 1000.0;
    } else {
        units = runPpl(*lm, evalCtx, nVocab, allowed, text, opts, tokenMetrics, evalSeconds);
        if (units < 0) {
            std::fprintf(stderr, "evaluation decode failed\n");
            return 1;
        }
    }

    llama_free(evalCtx);

    BenchResult bench;
    if (opts.bench) {
        std::vector<int> sample = lm->tokenize(text.substr(0, std::min<size_t>(text.size(), 4000)));
        bench = benchmark(*lm, sample, opts.threads, opts.benchIters, opts.window, xbcToken);
    }

    double wordPpl = 0.0;
    double wordTop1 = 0.0;
    double wordTop5 = 0.0;
    double tokenPpl = 0.0;
    if (opts.mode == "fuse") {
        const char *names[4] = {"LM first", "ngram first", "RRF w=0.5", "RRF w=1.0"};
        std::printf("model            %s\n", lm->adapter->metadata.name.c_str());
        std::printf("corpus           %s\n", opts.textPath.c_str());
        std::printf("mode             fusion comparison (target in candidates: %d/%d words)\n",
                    fuseMetrics.covered, fuseMetrics.words);
        for (int scheme = 0; scheme < 4; scheme++) {
            std::printf("%-16s top-1 %5.1f%%   top-5 %5.1f%%\n", names[scheme],
                        fuseMetrics.words > 0
                                ? 100.0 * fuseMetrics.top1[scheme] / fuseMetrics.words : 0.0,
                        fuseMetrics.words > 0
                                ? 100.0 * fuseMetrics.top5[scheme] / fuseMetrics.words : 0.0);
        }
    }
    if (opts.mode == "nwp") {
        wordPpl = wordMetrics.nllTokens > 0
                ? std::exp(wordMetrics.nllSum / wordMetrics.nllTokens) : 0.0;
        wordTop1 = wordMetrics.words > 0
                ? 100.0 * wordMetrics.top1 / wordMetrics.words : 0.0;
        wordTop5 = wordMetrics.words > 0
                ? 100.0 * wordMetrics.top5 / wordMetrics.words : 0.0;
        tokenPpl = wordPpl; // same normalisation, reported once
    } else {
        tokenPpl = tokenMetrics.tokens > 0
                ? std::exp(tokenMetrics.nllSum / tokenMetrics.tokens) : 0.0;
    }

    const double stepMean = bench.stepMs.empty()
            ? 0.0
            : std::accumulate(bench.stepMs.begin(), bench.stepMs.end(), 0.0) /
                      (double) bench.stepMs.size();
    const double keyMean = bench.keystrokeMs.empty()
            ? 0.0
            : std::accumulate(bench.keystrokeMs.begin(), bench.keystrokeMs.end(), 0.0) /
                      (double) bench.keystrokeMs.size();

    std::printf("model            %s\n", lm->adapter->metadata.name.c_str());
    std::printf("corpus           %s\n", opts.textPath.c_str());
    std::printf("mode             %s\n", label.c_str());
    std::printf("threads          %d\n", opts.threads);
    if (opts.mode == "nwp") {
        std::printf("context limit    %d chars / %d spaces\n", opts.contextChars,
                    opts.contextSpaces);
    }
    if (opts.mode == "nwp") {
        std::printf("words            %d (%d tokens scored, %d skipped)\n",
                    wordMetrics.words, wordMetrics.nllTokens, wordMetrics.skipped);
        std::printf("word perplexity  %.2f\n", wordPpl);
        std::printf("word top-1       %.1f%%\n", wordTop1);
        std::printf("word top-5       %.1f%%\n", wordTop5);
        std::printf("word top-10      %.1f%%\n",
                    wordMetrics.words > 0 ? 100.0 * wordMetrics.top10 / wordMetrics.words : 0.0);
        std::printf("word top-20      %.1f%%\n",
                    wordMetrics.words > 0 ? 100.0 * wordMetrics.top20 / wordMetrics.words : 0.0);
        std::printf("median rank      %.0f\n",
                    percentile(std::vector<double>(wordMetrics.ranks.begin(),
                                                    wordMetrics.ranks.end()), 0.50));
        std::printf("words/s          %.2f\n",
                    evalSeconds > 0 ? wordMetrics.words / evalSeconds : 0.0);
        std::printf("predict ms       mean %.2f  p50 %.2f  p95 %.2f\n",
                    wordMetrics.decodeMs.empty() ? 0.0 : evalSeconds * 1000.0 / wordMetrics.words,
                    percentile(wordMetrics.decodeMs, 0.50),
                    percentile(wordMetrics.decodeMs, 0.95));
    } else {
        std::printf("tokens           %d\n", tokenMetrics.tokens);
        std::printf("token perplexity %.3f\n", tokenPpl);
        std::printf("eval tokens/s    %.1f\n",
                    evalSeconds > 0 ? tokenMetrics.tokens / evalSeconds : 0.0);
    }
    if (opts.bench) {
        std::printf("prefill          %.2f ms for %d tokens (%.1f tok/s)\n", bench.prefillMs,
                    bench.prefillTokens,
                    bench.prefillMs > 0 ? 1000.0 * bench.prefillTokens / bench.prefillMs : 0.0);
        std::printf("single token     mean %.3f ms  p50 %.3f ms\n", stepMean,
                    percentile(bench.stepMs, 0.50));
        std::printf("keystroke (2 dec) mean %.3f ms  p50 %.3f ms\n", keyMean,
                    percentile(bench.keystrokeMs, 0.50));
        std::printf("word step (batch3) mean %.3f ms  p50 %.3f ms\n",
                    bench.sampleStepMs.empty() ? 0.0
                                               : std::accumulate(bench.sampleStepMs.begin(),
                                                                 bench.sampleStepMs.end(), 0.0) /
                                                         (double) bench.sampleStepMs.size(),
                    percentile(bench.sampleStepMs, 0.50));
    }

    if (!opts.jsonPath.empty()) {
        std::ofstream out(opts.jsonPath);
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", opts.jsonPath.c_str());
            return 1;
        }
        out << "{\n"
            << "  \"model\": \"" << lm->adapter->metadata.name << "\",\n"
            << "  \"corpus\": \"" << opts.textPath << "\",\n"
            << "  \"mode\": \"" << opts.mode << "\",\n"
            << "  \"threads\": " << opts.threads << ",\n"
            << "  \"window\": " << opts.window << ",\n"
            << "  \"units\": " << units << ",\n";
        if (opts.mode == "nwp") {
            out << "  \"words\": " << wordMetrics.words << ",\n"
                << "  \"words_skipped\": " << wordMetrics.skipped << ",\n"
                << "  \"scored_tokens\": " << wordMetrics.nllTokens << ",\n"
                << "  \"word_perplexity\": " << wordPpl << ",\n"
                << "  \"word_top1_pct\": " << wordTop1 << ",\n"
                << "  \"word_top5_pct\": " << wordTop5 << ",\n"
                << "  \"word_top10_pct\": "
                << (wordMetrics.words > 0 ? 100.0 * wordMetrics.top10 / wordMetrics.words : 0.0)
                << ",\n"
                << "  \"word_top20_pct\": "
                << (wordMetrics.words > 0 ? 100.0 * wordMetrics.top20 / wordMetrics.words : 0.0)
                << ",\n"
                << "  \"predict_ms_mean\": "
                << (wordMetrics.words > 0 ? evalSeconds * 1000.0 / wordMetrics.words : 0.0)
                << ",\n"
                << "  \"predict_ms_p50\": " << percentile(wordMetrics.decodeMs, 0.50) << ",\n"
                << "  \"predict_ms_p95\": " << percentile(wordMetrics.decodeMs, 0.95) << ",\n";
        } else {
            out << "  \"tokens\": " << tokenMetrics.tokens << ",\n"
                << "  \"token_perplexity\": " << tokenPpl << ",\n"
                << "  \"eval_tokens_per_s\": "
                << (evalSeconds > 0 ? tokenMetrics.tokens / evalSeconds : 0.0) << ",\n";
        }
        out << "  \"single_token_ms_mean\": " << stepMean << ",\n"
            << "  \"keystroke_ms_mean\": " << keyMean << ",\n"
            << "  \"keystroke_ms_p50\": " << percentile(bench.keystrokeMs, 0.50) << ",\n"
            << "  \"word_step_ms_p50\": " << percentile(bench.sampleStepMs, 0.50) << "\n"
            << "}\n";
    }

    return 0;
}
