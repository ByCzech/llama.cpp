#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;

static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

static void emit(const json & value) {
    std::cout << value.dump() << std::endl;
}

static void phase(const char * name) {
    emit({{"phase", name}});
}

static int positive_number(const char * text) {
    size_t n = 0;
    const int value = std::stoi(text, &n);
    if (text[n] || value <= 0) {
        throw std::runtime_error("invalid positive integer");
    }
    return value;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const char * path, int needed) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open prompt corpus");
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (text.empty() || text.size() > 16*1024*1024) {
        throw std::runtime_error("prompt corpus must contain 1 byte to 16 MiB");
    }
    const int32_t size = static_cast<int32_t>(text.size());
    const int32_t length = llama_tokenize(vocab, text.data(), size, nullptr, 0, true, false);
    if (length >= 0 || length == INT32_MIN) {
        throw std::runtime_error("cannot size the tokenized prompt");
    }
    std::vector<llama_token> tokens(-length);
    const int32_t count = llama_tokenize(vocab, text.data(), size, tokens.data(), tokens.size(), true, false);
    if (count < needed) {
        throw std::runtime_error("prompt corpus gives " + std::to_string(count) + " tokens, need " + std::to_string(needed));
    }
    tokens.resize(needed);
    return tokens;
}

static std::string token_fingerprint(const std::vector<llama_token> & tokens) {
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t token : tokens) {
        for (int shift = 0; shift < 32; shift += 8) {
            hash = (hash ^ ((token >> shift) & 255u)) * 1099511628211ULL;
        }
    }
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}

struct batch_buffer {
    llama_batch batch;

    explicit batch_buffer(int n) : batch(llama_batch_init(n, 0, 1)) {}
    ~batch_buffer() { llama_batch_free(batch); }
};

static void decode(llama_context * ctx, llama_batch & batch, const llama_token * tokens, int pos, int count) {
    batch.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == count - 1;
    }
    const int rc = llama_decode(ctx, batch);
    if (rc != 0) {
        throw std::runtime_error("llama_decode returned " + std::to_string(rc) + " at position " + std::to_string(pos));
    }
}

static void dump_logits(std::ofstream & file, llama_context * ctx, size_t n_vocab) {
    const auto * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        throw std::runtime_error("missing logits");
    }
    if (!file.write(reinterpret_cast<const char *>(logits), n_vocab*sizeof(float))) {
        throw std::runtime_error("cannot write logits");
    }
}

static void run(char ** args) {
    const int depth   = positive_number(args[5]);
    const int gen     = positive_number(args[6]);
    const int n_batch = positive_number(args[7]);
    const int n_ubatch = positive_number(args[8]);
    const int threads = positive_number(args[9]);
    const int requested_ctx = positive_number(args[10]);
    if (int64_t(depth) + gen > requested_ctx || n_ubatch > n_batch) {
        throw std::runtime_error("invalid context or batch size");
    }

    llama_backend_init();
    ggml_backend_load_all();
    ggml_backend_dev_t device = ggml_backend_dev_by_name(args[3]);
    if (!device) {
        throw std::runtime_error("device is unavailable: " + std::string(args[3]));
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    json vram_before = nullptr;
    if (props.device_id) {
        const auto path = std::filesystem::path("/sys/bus/pci/devices") / props.device_id / "mem_info_vram_used";
        std::ifstream file(path);
        uint64_t bytes;
        if (file >> bytes) {
            vram_before = bytes;
        }
    }
    emit({{"phase", "before_load"}, {"device", props.name}, {"gpu", props.description},
          {"pci", props.device_id ? props.device_id : ""}, {"device_total_bytes", props.memory_total},
          {"vram_before_bytes", vram_before}});

    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {device, nullptr};
    const bool cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    mp.devices = devices;
    mp.n_gpu_layers = cpu ? 0 : -1;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;

    phase("model_load");
    auto start = clock_type::now();
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(args[2], mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("cannot load model");
    }
    const double model_sec = elapsed(start);
    const auto * vocab = llama_model_get_vocab(model.get());
    const uint32_t n_vocab = llama_vocab_n_tokens(vocab);
    auto tokens = tokenize(vocab, args[4], depth + gen);

    phase("context_init");
    auto cp = llama_context_default_params();
    cp.n_ctx = requested_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_seq_max = 1;
    cp.n_rs_seq = 0;
    cp.n_outputs_max = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    start = clock_type::now();
    const std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), cp), llama_free);
    if (!context) {
        throw std::runtime_error("cannot initialize context");
    }
    auto * ctx = context.get();
    const double init_sec = elapsed(start);
    const int actual_batch = llama_n_batch(ctx);
    if (llama_n_ctx_seq(ctx) < uint32_t(depth + gen) || actual_batch <= 0) {
        throw std::runtime_error("effective context too small");
    }
    batch_buffer batch(actual_batch);
    auto * memory = llama_get_memory(ctx);
    if (!memory) {
        throw std::runtime_error("model has no decoding memory");
    }

    phase("warmup");
    const int warm = std::min({depth, actual_batch, static_cast<int>(llama_n_ubatch(ctx))});
    decode(ctx, batch.batch, tokens.data(), 0, warm);
    llama_synchronize(ctx);
    const bool verify_state = std::getenv("TL_INKLING_VERIFY_STATE") != nullptr;
    std::vector<uint8_t> saved;
    if (verify_state) {
        saved.resize(llama_state_seq_get_size(ctx, 0));
        if (saved.empty() || llama_state_seq_get_data(ctx, saved.data(), saved.size(), 0) != saved.size()) {
            throw std::runtime_error("cannot save warmup sequence");
        }
    }
    decode(ctx, batch.batch, tokens.data() + warm, warm, 1);
    llama_synchronize(ctx);
    if (verify_state) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            throw std::runtime_error("missing warmup logits");
        }
        const std::vector<float> expected(logits, logits + n_vocab);
        llama_memory_clear(memory, true);
        if (llama_state_seq_set_data(ctx, saved.data(), saved.size(), 0) != saved.size() ||
            llama_memory_seq_pos_max(memory, 0) != warm - 1) {
            throw std::runtime_error("cannot restore warmup sequence");
        }
        decode(ctx, batch.batch, tokens.data() + warm, warm, 1);
        llama_synchronize(ctx);
        logits = llama_get_logits_ith(ctx, -1);
        if (!logits || !std::equal(expected.begin(), expected.end(), logits)) {
            throw std::runtime_error("warmup logits changed after restoring the sequence");
        }
    }
    llama_memory_clear(memory, true);
    llama_synchronize(ctx);

    std::ofstream file;
    const bool capture = std::string(args[11]) != "-";
    if (capture) {
        file.open(args[11], std::ios::binary);
        const uint32_t header[] = {n_vocab, uint32_t(gen + 1)};
        if (!file.write(reinterpret_cast<const char *>(header), sizeof(header))) {
            throw std::runtime_error("cannot open output logits");
        }
    }

    phase("prefill");
    start = clock_type::now();
    int next_progress = 4096;
    for (int pos = 0; pos < depth;) {
        const int size = std::min(actual_batch, depth - pos);
        decode(ctx, batch.batch, tokens.data() + pos, pos, size);
        pos += size;
        if (pos >= next_progress && pos < depth) {
            emit({{"prefill_submitted", pos}, {"depth", depth}});
            next_progress += 4096;
        }
    }
    llama_synchronize(ctx);
    const double pp_sec = elapsed(start);
    const auto pos_prefill = llama_memory_seq_pos_max(memory, 0);
    if (pos_prefill != depth - 1) {
        throw std::runtime_error("unexpected prefill position: " + std::to_string(pos_prefill));
    }

    phase("decode");
    if (capture) {
        dump_logits(file, ctx, n_vocab);
    }
    double tg_sec = 0;
    for (int i = 0; i < gen; ++i) {
        start = clock_type::now();
        decode(ctx, batch.batch, tokens.data() + depth + i, depth + i, 1);
        llama_synchronize(ctx);
        tg_sec += elapsed(start);
        if (capture) {
            dump_logits(file, ctx, n_vocab);
        }
    }
    if (capture) {
        file.close();
        if (!file) {
            throw std::runtime_error("cannot flush logits file");
        }
    }
    const auto pos_final = llama_memory_seq_pos_max(memory, 0);
    if (pos_final != depth + gen - 1) {
        throw std::runtime_error("unexpected final position: " + std::to_string(pos_final));
    }
    phase("done");
    emit({{"result", {
        {"depth", depth}, {"tokens", gen}, {"token_fingerprint", token_fingerprint(tokens)},
        {"model_tensor_bytes", llama_model_size(model.get())}, {"n_vocab", n_vocab},
        {"n_ctx", llama_n_ctx(ctx)}, {"n_ctx_seq", llama_n_ctx_seq(ctx)}, {"n_batch", actual_batch},
        {"n_ubatch", llama_n_ubatch(ctx)}, {"n_rs_seq", llama_n_rs_seq(ctx)},
        {"prefill_pos", pos_prefill}, {"final_pos", pos_final},
        {"state_verified", verify_state},
        {"model_sec", model_sec}, {"context_sec", init_sec}, {"prefill_sec", pp_sec}, {"decode_sec", tg_sec},
        {"prefill_tok_s", depth/pp_sec}, {"decode_tok_s", gen/tg_sec}
    }}});
}

static void compare(const char * ref_path, const char * cand_path) {
    std::ifstream ref(ref_path, std::ios::binary);
    std::ifstream cand(cand_path, std::ios::binary);
    uint32_t ra[2]{}, rb[2]{};
    if (!ref.read(reinterpret_cast<char *>(ra), sizeof(ra)) ||
        !cand.read(reinterpret_cast<char *>(rb), sizeof(rb)) ||
        ra[0] != rb[0] || ra[1] != rb[1] || !ra[0] || !ra[1]) {
        throw std::runtime_error("invalid or incompatible logits headers");
    }
    const uint32_t cols = ra[0];
    const uint32_t rows = ra[1];
    const auto a_size = std::filesystem::file_size(ref_path);
    const auto b_size = std::filesystem::file_size(cand_path);
    if (a_size != b_size || cols > (a_size - sizeof(ra))/sizeof(float)/rows ||
        a_size - sizeof(ra) != uint64_t(cols)*rows*sizeof(float)) {
        throw std::runtime_error("wrong size for logits file");
    }

    std::vector<float> a(cols), b(cols);
    double max_abs = 0, square_sum = 0, kl_sum = 0, kl_max = 0;
    uint32_t same_top1 = 0;
    uint64_t different = 0;
    json checkpoints = json::array();
    for (uint32_t step = 0; step < rows; ++step) {
        if (!ref.read(reinterpret_cast<char *>(a.data()), cols*sizeof(float)) ||
            !cand.read(reinterpret_cast<char *>(b.data()), cols*sizeof(float))) {
            throw std::runtime_error("cannot read logits row");
        }
        uint32_t ia = 0, ib = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            if (!std::isfinite(a[j]) || !std::isfinite(b[j])) {
                throw std::runtime_error("non-finite logit at decode checkpoint " + std::to_string(step));
            }
            if (a[j] > a[ia]) {
                ia = j;
            }
            if (b[j] > b[ib]) {
                ib = j;
            }
        }
        double az = 0, bz = 0, expected = 0, row_abs = 0, row_square = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            const double ax = double(a[j]) - a[ia];
            const double bx = double(b[j]) - b[ib];
            const double weight = std::exp(ax);
            const double diff = double(a[j]) - b[j];
            az += weight;
            bz += std::exp(bx);
            expected += weight*(ax - bx);
            row_abs = std::max(row_abs, std::abs(diff));
            row_square += diff*diff;
            different += diff != 0;
        }
        const double kl = std::max(0.0, expected/az + std::log(bz/az));
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
        square_sum += row_square;
        max_abs = std::max(max_abs, row_abs);
        same_top1 += ia == ib;
        checkpoints.push_back({{"step", step}, {"kl", kl}, {"max_abs", row_abs},
            {"rms", std::sqrt(row_square/cols)}, {"ref_top1", ia}, {"candidate_top1", ib},
            {"ref_gap_at_candidate_top1", double(a[ia])-a[ib]}});
    }
    emit({{"rows", rows}, {"vocab", cols}, {"max_abs", max_abs},
          {"rms", std::sqrt(square_sum/(double(rows)*cols))}, {"different_logits", different},
          {"kl_mean", kl_sum/rows}, {"kl_max", kl_max}, {"same_top1", same_top1}, {"checkpoints", checkpoints}});
}

int main(int argc, char ** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "run" && argc == 12) {
            run(argv);
            llama_backend_free();
        } else if (mode == "compare" && argc == 4) {
            compare(argv[2], argv[3]);
        } else {
            throw std::runtime_error("expected run or compare");
        }
    } catch (const std::exception & err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
}
