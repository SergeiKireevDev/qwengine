// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

// QWENGINE_DRAFT_SHAPE="scale/cut[,scale/cut...]" sets the drafter proposal shaping
// per draft slot (entry j -> slot j; the last entry repeats for later slots). Default 0.6/0.9 for
// every slot: +7.8% +- 1.4% accepted drafts/round at t=1.0 (108 paired requests, fresh seeds);
// "1/1" restores the unshaped proposal. Outputs stay exact (verification uses the shaped q).
void apply_draft_shape(kernels::SamplingConfig& sampling) {
    static const std::vector<std::pair<float, float>> shape = [] {
        std::vector<std::pair<float, float>> out;
        const char* env = std::getenv("QWENGINE_DRAFT_SHAPE");
        std::string spec((env != nullptr && env[0] != '\0') ? env : "0.6/0.9");
        std::size_t start = 0;
        while (start < spec.size() && out.size() < 8) {
            const std::size_t end  = std::min(spec.find(',', start), spec.size());
            const std::string item = spec.substr(start, end - start);
            start                  = end + 1;
            if (item.empty()) continue;
            const std::size_t slash = item.find('/');
            float scale = 0.0f;
            float cut   = 0.0f;
            try {
                scale = std::stof(item.substr(0, slash));
                cut   = slash == std::string::npos ? 1.0f : std::stof(item.substr(slash + 1));
            } catch (const std::exception&) {
                throw std::invalid_argument("QWENGINE_DRAFT_SHAPE: bad entry '" + item + "'");
            }
            if (!std::isfinite(scale) || !std::isfinite(cut) || !(scale > 0.0f) || !(cut > 0.0f) ||
                cut > 1.0f) {
                throw std::invalid_argument("QWENGINE_DRAFT_SHAPE: bad entry '" + item + "'");
            }
            out.emplace_back(scale, cut);
        }
        if (out.empty()) { out.emplace_back(0.6f, 0.9f); }
        spdlog::info("draft shaping: {} per-slot entries from QWENGINE_DRAFT_SHAPE={}", out.size(),
                     spec);
        return out;
    }();
    if (shape.empty()) return;
    for (std::size_t j = 0; j < 8; ++j) {
        const auto& [scale, cut]       = shape[std::min(j, shape.size() - 1)];
        sampling.draft_temp_scale[j]   = scale;
        sampling.draft_cut[j]          = cut;
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    void run(std::promise<void>* ready);
    void start_runtime();
    void process(RequestState& request);
    void publish_stats();

    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    text::PromptLookup lookup_;
    std::vector<std::int32_t> seq_;
    // Images of `seq_` (their pad tokens are identical for every image: identity is the hash).
    struct SeqImage {
        std::int32_t begin = 0;
        std::int32_t count = 0;
        std::uint64_t hash = 0;
        bool operator==(const SeqImage&) const = default;
    };
    std::vector<SeqImage> seq_images_;
    // Length of the prompt that started `seq_` (the rest was generated). A new prompt that does
    // not contain all of it belongs to another conversation (or an edited history).
    std::int32_t seq_prompt_len_ = 0;
    // Parked conversations: sequences other than the active one. Each owns its snapshots above
    // the point where it was left and a host copy of its position-addressed state, so it can be
    // resumed without prefilling it again.
    struct ParkedConversation {
        std::vector<std::int32_t> seq;
        std::vector<SeqImage> images;
        std::int32_t prompt_len = 0;
        std::int32_t tokens     = 0; // position-addressed state saved for tokens < this
        std::vector<engine::SessionStore::Entry> snapshots;
        std::unique_ptr<PinnedHostBuffer> positions;
        std::uint64_t last_use = 0;
    };
    std::vector<ParkedConversation> parked_;
    std::uint32_t parked_slots_ = 0;
    std::uint64_t parked_clock_ = 0;
    [[nodiscard]] std::size_t parked_pinned_bytes() const noexcept {
        std::size_t bytes = 0;
        for (const ParkedConversation& c : parked_) {
            bytes += c.positions->size();
            for (const auto& e : c.snapshots) bytes += e.buffer->size();
        }
        return bytes;
    }
    void park_current(std::int32_t keep_position);
    // Most recently used image embeddings (host BF16 [tokens][2048]) by image hash.
    struct CachedImage {
        std::uint64_t hash = 0;
        std::int32_t count = 0;
        std::shared_ptr<const std::vector<std::uint16_t>> rows;
    };
    std::list<CachedImage> image_cache_;
    std::size_t image_cache_bytes_ = 0;
    std::shared_ptr<const std::vector<std::uint16_t>> image_rows(const text::PromptImage& image);
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{
                      options.chat_template_path, options.max_context,
                      options.vision &&
                          model::VisionEncoder::available(SafetensorsModel(options.model_dir)),
                      options.image_max_tokens});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop_dir              = options.loop_dir;
    ro.loop_depth            = options.loop_depth;
    ro.loop_cd_omega         = options.loop_cd_omega;
    ro.loop_cd_ref_first     = options.loop_cd_ref_first;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::K4V4:
        ro.kv = kernels::QsaKvFormat::K4V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16   = options.dense_bf16;
    ro.mtp          = mtp;
    ro.read_threads = options.read_threads;
    ro.vision       = options.vision;

    rt_     = std::make_unique<model::ModelRuntime>(ro);
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    runner_->warmup_graphs();
    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look);
    sessions_ = std::make_unique<engine::SessionStore>(options.snapshots);
    parked_slots_ = options.conversations;

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->loop_weights().vram_bytes() + rt_->ple_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    for (;;) {
        std::shared_ptr<RequestState> request;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
            request = std::move(queue.front());
            queue.pop_front();
            active  = true;
            current = request;
        }
        try {
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        publish_stats();
        std::lock_guard lock(mu);
        active = false;
        current.reset();
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    runner_.reset();
    rt_.reset();
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = sessions_->occupied();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + sessions_->pinned_bytes() + parked_pinned_bytes();
}

std::shared_ptr<const std::vector<std::uint16_t>>
Engine::Impl::image_rows(const text::PromptImage& image) {
    constexpr std::size_t kCacheBytes = std::size_t(512) << 20;
    const std::uint64_t hash          = image.image->hash;
    for (auto it = image_cache_.begin(); it != image_cache_.end(); ++it) {
        if (it->hash == hash && it->count == image.count) {
            image_cache_.splice(image_cache_.begin(), image_cache_, it);
            return image_cache_.front().rows;
        }
    }
    const auto t0 = Clock::now();
    auto rows     = std::make_shared<const std::vector<std::uint16_t>>(rt_->encode_image(*image.image));
    if (rows->size() != std::size_t(image.count) * dims::kHidden) {
        throw std::logic_error("vision encoder returned an unexpected number of rows");
    }
    spdlog::info("image {}x{} (source {}x{}): {} tokens encoded in {:.0f} ms", image.image->width,
                 image.image->height, image.image->source_width, image.image->source_height,
                 image.count, seconds_between(t0, Clock::now()) * 1000.0);
    image_cache_.push_front({hash, image.count, rows});
    image_cache_bytes_ += rows->size() * 2;
    while (image_cache_.size() > 1 && image_cache_bytes_ > kCacheBytes) {
        image_cache_bytes_ -= image_cache_.back().rows->size() * 2;
        image_cache_.pop_back();
    }
    return rows;
}

void Engine::Impl::park_current(std::int32_t keep_position) {
    // Snapshots above `keep_position` go with the parked conversation; those at or below stay
    // with the active sequence, which keeps that prefix.
    auto snapshots = sessions_->extract_above(keep_position);
    if (snapshots.empty()) return;
    std::int32_t top = 0;
    for (const auto& e : snapshots) top = std::max(top, e.position);
    const auto t_park = Clock::now();
    ParkedConversation pc;
    try {
        pc.positions = std::make_unique<PinnedHostBuffer>(rt_->position_bytes(top));
    } catch (const std::exception& error) {
        spdlog::warn("parking buffer allocation failed: {}", error.what());
        sessions_->recycle(std::move(snapshots));
        return;
    }
    rt_->save_positions(pc.positions->data(), top);
    pc.seq        = seq_;
    pc.images     = seq_images_;
    pc.prompt_len = std::min(seq_prompt_len_, static_cast<std::int32_t>(seq_.size()));
    pc.tokens     = top;
    pc.snapshots  = std::move(snapshots);
    pc.last_use   = ++parked_clock_;
    // A parked conversation this one extends is an older copy of it.
    for (auto it = parked_.begin(); it != parked_.end();) {
        if (it->seq.size() <= pc.seq.size() &&
            std::equal(it->seq.begin(), it->seq.end(), pc.seq.begin())) {
            sessions_->recycle(std::move(it->snapshots));
            it = parked_.erase(it);
        } else {
            ++it;
        }
    }
    while (parked_.size() >= parked_slots_) {
        auto oldest = std::min_element(parked_.begin(), parked_.end(),
                                       [](const ParkedConversation& a, const ParkedConversation& b) {
                                           return a.last_use < b.last_use;
                                       });
        sessions_->recycle(std::move(oldest->snapshots));
        parked_.erase(oldest);
    }
    const std::size_t bytes = pc.positions->size();
    parked_.push_back(std::move(pc));
    spdlog::info("parked conversation of {} tokens ({:.0f} MiB) in {:.0f} ms ({} parked)", top,
                 double(bytes) / double(1 << 20), seconds_between(t_park, Clock::now()) * 1e3,
                 parked_.size());
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    apply_draft_shape(sampling);
    runner_->set_sampling(sampling);

    // Session reuse.
    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            // Image tokens are the same id for every image: a prefix is common only up to the
            // first image that differs.
            const auto same = [](const SeqImage& a, const text::PromptImage& b) {
                return a.begin == b.begin && a.count == b.count && a.hash == b.image->hash;
            };
            const auto common = [&](const std::vector<std::int32_t>& seq,
                                    const std::vector<SeqImage>& seq_images) {
                std::size_t lcp = engine::common_prefix(seq, prompt);
                for (const text::PromptImage& image : rq.prompt.images) {
                    if (std::size_t(image.begin) >= lcp) continue;
                    if (std::none_of(seq_images.begin(), seq_images.end(),
                                     [&](const SeqImage& old) { return same(old, image); })) {
                        lcp = std::size_t(image.begin);
                    }
                }
                for (const SeqImage& old : seq_images) {
                    if (std::size_t(old.begin) >= lcp) continue;
                    if (std::none_of(
                            rq.prompt.images.begin(), rq.prompt.images.end(),
                            [&](const text::PromptImage& image) { return same(old, image); })) {
                        lcp = std::size_t(old.begin);
                    }
                }
                return lcp;
            };
            const std::size_t lcp = common(seq_, seq_images_);
            const std::int32_t from_active = sessions_->best_position(lcp, prompt.size());

            // Best parked conversation: the one whose snapshots allow the longest reuse.
            std::size_t best = parked_.size(), best_lcp = 0;
            std::int32_t from_parked = 0;
            for (std::size_t i = 0; i < parked_.size(); ++i) {
                const std::size_t l = common(parked_[i].seq, parked_[i].images);
                std::vector<std::int32_t> positions;
                for (const auto& e : parked_[i].snapshots) positions.push_back(e.position);
                const auto index = engine::select_snapshot(positions, l, prompt.size());
                if (index && positions[*index] > from_parked) {
                    from_parked = positions[*index];
                    best        = i;
                    best_lcp    = l;
                }
            }
            bool resume_parked = from_parked > from_active;

            // The active sequence is about to be abandoned or cut below the end of its own
            // prompt: this request is another conversation, keep the active one for later.
            if (parked_slots_ > 0 && !seq_.empty() &&
                (resume_parked || lcp < std::size_t(seq_prompt_len_))) {
                std::vector<std::int32_t> resumed;
                if (resume_parked) {
                    parked_[best].last_use = ++parked_clock_; // not the one to evict
                    resumed                = parked_[best].seq;
                }
                park_current(resume_parked ? 0 : from_active);
                if (resume_parked) {
                    // Parking reorders (and with one slot evicts) parked conversations.
                    best = parked_.size();
                    for (std::size_t i = 0; i < parked_.size(); ++i) {
                        if (parked_[i].seq == resumed) best = i;
                    }
                    resume_parked = best != parked_.size();
                }
            }

            if (resume_parked) {
                const auto t_resume    = Clock::now();
                ParkedConversation& pc = parked_[best];
                rt_->load_positions(pc.positions->data(), pc.tokens, from_parked);
                if (best_lcp >= std::size_t(pc.prompt_len)) {
                    // Continuation: the conversation becomes the active sequence.
                    sessions_->adopt(std::move(pc.snapshots));
                    parked_.erase(parked_.begin() + std::ptrdiff_t(best));
                    reused = sessions_->restore_best(*rt_, best_lcp, prompt.size());
                    if (reused != from_parked) {
                        // A snapshot the choice relied on did not fit the store: start over.
                        reused = 0;
                    }
                } else {
                    // Branch off a shared prefix: the parked conversation stays as it is.
                    const auto entry = std::find_if(
                        pc.snapshots.begin(), pc.snapshots.end(),
                        [&](const auto& e) { return e.position == from_parked; });
                    sessions_->clear();
                    rt_->restore_from(entry->buffer->data(), entry->position, entry->history);
                    pc.last_use = ++parked_clock_;
                    reused      = from_parked;
                }
                spdlog::info("resumed parked conversation at {} tokens in {:.0f} ms ({} parked)",
                             reused, seconds_between(t_resume, Clock::now()) * 1e3,
                             parked_.size());
            } else {
                reused = sessions_->restore_best(*rt_, lcp, prompt.size());
            }
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        seq_images_.clear();
        sessions_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    seq_prompt_len_ = static_cast<std::int32_t>(prompt.size());
    seq_images_.clear();
    for (const text::PromptImage& image : rq.prompt.images) {
        seq_images_.push_back({image.begin, image.count, image.image->hash});
    }
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        // SessionStore is an LRU ring of `slots` entries, so earlier 4096-token snapshots during a
        // long prefill are guaranteed to be evicted before prefill finishes. Only taking the tail
        // `slots` boundaries yields the identical final snapshot set while avoiding dozens/hundreds
        // of wasted PCIe D2H copies and GPU stalls (and allowing SWA ring writes to skip earlier chunks).
        const std::int32_t snap_slots = static_cast<std::int32_t>(sessions_->slots());
        const std::int32_t min_snap_pos =
            snap_slots > 0 ? std::max<std::int32_t>(0, n - snap_slots * engine::kSnapshotInterval)
                           : n;
        hooks.min_snapshot_position = min_snap_pos;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position >= min_snap_pos &&
                position % engine::kSnapshotInterval == 0) {
                sessions_->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        // Vision: embeddings of every image with tokens at or after the reuse point. (The MTP
        // layer of position reused - 1 was built with the token at `reused`, which is unchanged.)
        std::vector<std::shared_ptr<const std::vector<std::uint16_t>>> image_rows_alive;
        std::vector<model::ImageEmbeds> image_embeds;
        for (const text::PromptImage& image : rq.prompt.images) {
            if (image.begin + image.count <= reused) continue;
            if (rq.cancelled.load()) break;
            image_rows_alive.push_back(image_rows(image));
            image_embeds.push_back({image.begin, image.count, image_rows_alive.back()->data()});
        }
        struct ClearImageEmbeds {
            model::ModelRuntime& rt;
            ~ClearImageEmbeds() {
                try {
                    rt.set_image_embeds({});
                } catch (...) {
                }
            }
        } clear_image_embeds{*rt_};
        if (!image_embeds.empty()) rt_->set_image_embeds(image_embeds);
        try {
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                         &hooks);
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            seq_prompt_len_ = std::min(seq_prompt_len_, cancelled.position);
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        sessions_->take(*rt_);  // prompt end

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf{};
        std::copy(std::begin(step.mtp_conf), std::end(step.mtp_conf), mtp_conf.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf_expected{};
        std::copy(std::begin(step.mtp_conf_expected), std::end(step.mtp_conf_expected),
                  mtp_conf_expected.begin());
        int mtp_available = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p, 0,
                                    std::span<const float>(mtp_conf.data(), std::size_t(mtp_available)),
                                    std::span<const float>(mtp_conf_expected.data(),
                                                           std::size_t(mtp_available)));
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            std::copy(std::begin(r.mtp_conf), std::end(r.mtp_conf), mtp_conf.begin());
            std::copy(std::begin(r.mtp_conf_expected), std::end(r.mtp_conf_expected),
                      mtp_conf_expected.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        sessions_->take(*rt_);  // generation end
    } catch (...) {
        seq_.clear();
        seq_images_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
