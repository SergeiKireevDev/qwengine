#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  int32_t loop_passes = 1;
  int32_t base_qsa = kQsaCaches;
  int32_t core_qsa_first = 0;
  int32_t core_qsa_count = 0;
  int32_t num_qsa = kQsaCaches;
  std::vector<std::size_t> gdn_pools, gdn_records;
  std::size_t gdn_control = 0;
  std::vector<std::size_t> kv, indexer;
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0, gdn_rec_bytes = 0, kv_bytes = 0, indexer_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  if (o.loop_passes < 1 || o.loop_passes > 8) {
    throw std::invalid_argument("loop_passes must be in [1, 8]");
  }
  Layout l;
  l.loop_passes = o.loop_passes;
  l.base_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  if (l.loop_passes > 1) {
    if (o.loop_core_start <= dims::kPleLayer || o.loop_core_start >= o.loop_core_end ||
        o.loop_core_end > dims::kLayers) {
      throw std::invalid_argument("invalid loop core range in StateOptions");
    }
    int32_t first_q = -1;
    int32_t count_q = 0;
    for (int32_t lid = o.loop_core_start; lid < o.loop_core_end; ++lid) {
      if (dims::is_qsa_layer(lid)) {
        if (first_q < 0) first_q = dims::qsa_index(lid);
        ++count_q;
      }
    }
    l.core_qsa_first = first_q < 0 ? 0 : first_q;
    l.core_qsa_count = count_q;
  }
  l.num_qsa = l.base_qsa + (l.loop_passes - 1) * l.core_qsa_count;
  l.gdn_pools.resize(std::size_t(l.loop_passes));
  l.gdn_records.resize(std::size_t(l.loop_passes));
  l.kv.resize(std::size_t(l.num_qsa));
  l.indexer.resize(std::size_t(l.num_qsa));

  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_rec_bytes = kernels::gdn_records_bytes();
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    l.gdn_pools[std::size_t(p)] = off;   off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records[std::size_t(p)] = off; off = align_up(off + l.gdn_rec_bytes);
  }
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap);
  l.indexer_bytes = kernels::indexer_state_bytes(cap);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)] = off;      off = align_up(off + l.kv_bytes);
    l.indexer[std::size_t(i)] = off; off = align_up(off + l.indexer_bytes);
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, cap);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(cap)});
    // Block keys: one 128-wide bf16 row per 4 tokens, after the 16-entry raw-key ring.
    const std::size_t keys = std::size_t(cap / 4) * 128 * 2;
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2), keys, keys / std::size_t(cap)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  loop_passes_ = l.loop_passes;
  base_qsa_caches_ = l.base_qsa;
  core_qsa_first_ = l.core_qsa_first;
  core_qsa_count_ = l.core_qsa_count;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pools_.resize(std::size_t(l.loop_passes));
  gdn_records_.resize(std::size_t(l.loop_passes));
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    gdn_pools_[std::size_t(p)] =
        kernels::gdn_state_pool_bind(base + l.gdn_pools[std::size_t(p)], l.gdn_pool_bytes, 1);
    gdn_records_[std::size_t(p)] =
        kernels::gdn_records_bind(base + l.gdn_records[std::size_t(p)], l.gdn_rec_bytes);
  }
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  qsa_.resize(std::size_t(l.num_qsa));
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_);
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    if (align_up(16 * 128 * 2) + std::size_t(capacity_ / 4) * 128 * 2 > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_recurrent_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_conv_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
  const int32_t qidx = dims::qsa_index(layer);
  if (pass == 0) return qidx;
  if (pass < 0 || pass >= loop_passes_ || layer < options_.loop_core_start ||
      layer >= options_.loop_core_end || !dims::is_qsa_layer(layer)) {
    throw std::out_of_range("qsa_cache_index: invalid layer/pass");
  }
  return base_qsa_caches_ + (pass - 1) * core_qsa_count_ + (qidx - core_qsa_first_);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(2 * loop_passes_ + 1 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  for (int32_t p = 0; p < loop_passes_; ++p) {
    r.push_back({gdn_pools_[std::size_t(p)].recurrent, kernels::gdn_state_slot_recurrent_bytes()});
    r.push_back({gdn_pools_[std::size_t(p)].conv, kernels::gdn_state_slot_conv_bytes()});
  }
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  return r;
}

std::vector<ModelState::Region> ModelState::position_prefix_regions(int32_t tokens) const {
  std::vector<Region> out;
  if (tokens <= 0) return out;
  const std::size_t paged = (std::size_t(std::min(tokens, capacity_)) + 63) / 64 * 64;
  for (const PositionRegion& r : position_regions(options_)) {
    out.push_back({base_ + r.offset, std::min(r.bytes, paged * r.bytes_per_token)});
  }
  return out;
}

}  // namespace qwengine::model
