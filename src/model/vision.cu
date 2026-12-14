// Qwen4 vision tower. See vision.h.
#include "model/vision.h"

#include "core/device.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qwengine::model {
namespace {

constexpr int kDepth      = 27;
constexpr int kHidden     = 1152;
constexpr int kHeads      = 16;
constexpr int kHeadDim    = kHidden / kHeads; // 72
constexpr int kQkv        = 3 * kHidden;
constexpr int kMlp        = 4304;
constexpr int kPatchDim   = 3 * 16 * 16; // temporal pair folded into the weight
constexpr int kPosSide    = 48;
constexpr int kMerged     = 4 * kHidden; // 4608
constexpr int kOut        = 2048;
constexpr float kLnEps    = 1.0e-6F;
constexpr float kTheta    = 10000.0F;

void cublas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision: cuBLAS failure in ") + what + " (status " +
                                 std::to_string(int(status)) + ")");
    }
}

// ------------------------------------------------------------------------------- kernels

// y[r][:] = (x[r][:] - mean) / sqrt(var + eps) * w + b; one block per row.
__global__ void layer_norm_kernel(const float* x, const float* w, const float* b, float* y,
                                  int n, float eps) {
    const float* row = x + std::size_t(blockIdx.x) * n;
    float* out       = y + std::size_t(blockIdx.x) * n;
    __shared__ float red[2][256];
    float sum = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += row[i];
    red[0][threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (int(threadIdx.x) < step) red[0][threadIdx.x] += red[0][threadIdx.x + step];
        __syncthreads();
    }
    const float mean = red[0][0] / float(n);
    float var        = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = row[i] - mean;
        var += d * d;
    }
    red[1][threadIdx.x] = var;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (int(threadIdx.x) < step) red[1][threadIdx.x] += red[1][threadIdx.x + step];
        __syncthreads();
    }
    const float inv = rsqrtf(red[1][0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (row[i] - mean) * inv * w[i] + b[i];
}

// act: 0 none, 1 GELU (tanh approximation), 2 GELU (erf).
__global__ void bias_act_kernel(float* y, const float* bias, std::int64_t total, int n, int act) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = y[i] + bias[i % n];
    if (act == 1) {
        v = 0.5F * v * (1.0F + tanhf(0.7978845608028654F * (v + 0.044715F * v * v * v)));
    } else if (act == 2) {
        v = 0.5F * v * (1.0F + erff(v * 0.7071067811865476F));
    }
    y[i] = v;
}

// x += t + bias
__global__ void residual_bias_kernel(float* x, const float* t, const float* bias,
                                     std::int64_t total, int n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += t[i] + bias[i % n];
}

// x[p][d] = bias[d] + sum_k w[p][k] * pos[idx[p][k]][d]
__global__ void pos_embed_kernel(float* x, const float* pos, const std::int32_t* idx,
                                 const float* weight, const float* bias, std::int64_t total) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::int64_t p = i / kHidden;
    const int d          = int(i % kHidden);
    float v              = bias[d];
    for (int k = 0; k < 4; ++k) v += weight[p * 4 + k] * pos[std::int64_t(idx[p * 4 + k]) * kHidden + d];
    x[i] = v;
}

// Axial 2-D RoPE on the q and k thirds of qkv [P][3456]: per head, pair j in [0, 36) rotates
// (x[j], x[j + 36]) by position[axis] * theta^(-local / 18), axis = j / 18 (0 = row, 1 = column),
// local = j % 18.
__global__ void rope_kernel(float* qkv, const std::int32_t* positions, std::int64_t patches) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int kPairs = kHeadDim / 2;       // 36
    constexpr int kPerPatch = 2 * kHeads * kPairs; // q and k
    if (i >= patches * kPerPatch) return;
    const std::int64_t p = i / kPerPatch;
    const int r          = int(i % kPerPatch);
    const int head       = r / kPairs; // 0..31: q heads then k heads
    const int pair       = r % kPairs;
    const int axis       = pair / (kPairs / 2);
    const int local      = pair % (kPairs / 2);
    const float freq     = powf(kTheta, -float(local) / float(kPairs / 2));
    const float angle    = float(positions[std::int64_t(axis) * patches + p]) * freq;
    float s, c;
    sincosf(angle, &s, &c);
    float* base        = qkv + p * kQkv + head * kHeadDim;
    const float first  = base[pair];
    const float second = base[pair + kPairs];
    base[pair]          = first * c - second * s;
    base[pair + kPairs] = second * c + first * s;
}

// In-place softmax of every column (contiguous `n` floats) of a column-major [n][cols] matrix.
__global__ void softmax_columns_kernel(float* s, int n) {
    float* column = s + std::size_t(blockIdx.x) * n;
    __shared__ float red[256];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, column[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (int(threadIdx.x) < step) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + step]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(column[i] - m);
        column[i]     = e;
        sum          += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (int(threadIdx.x) < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = 1.0F / red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) column[i] *= inv;
}

__global__ void to_bf16_kernel(const float* x, __nv_bfloat16* y, std::int64_t total) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16_rn(x[i]);
}

unsigned blocks_for(std::int64_t total, int threads = 256) {
    return static_cast<unsigned>((total + threads - 1) / threads);
}

struct Scratch {
    void* p = nullptr;
    explicit Scratch(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(bytes, 16))); }
    ~Scratch() { cudaFree(p); }
    Scratch(const Scratch&)            = delete;
    Scratch& operator=(const Scratch&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};

struct Block {
    const float *norm1_w, *norm1_b, *qkv_w, *qkv_b, *proj_w, *proj_b;
    const float *norm2_w, *norm2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

} // namespace

struct VisionEncoder::Impl {
    float* arena            = nullptr;
    std::size_t arena_elems = 0;
    cublasHandle_t cublas   = nullptr;
    const float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr;
    Block blocks[kDepth]{};
    const float *merger_norm_w = nullptr, *merger_norm_b = nullptr;
    const float *merger_fc1_w = nullptr, *merger_fc1_b = nullptr;
    const float *merger_fc2_w = nullptr, *merger_fc2_b = nullptr;

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
        if (arena) cudaFree(arena);
    }

    // y [rows][out] = x [rows][in] . W^T (+ beta * y); W row-major [out][in].
    void linear(const float* x, std::int64_t rows, int in, const float* w, int out, float* y,
                float beta = 0.0F) const {
        const float one = 1.0F;
        cublas_check(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, out, int(rows), in, &one, w, in,
                                 x, in, &beta, y, out),
                     "linear");
    }
};

bool VisionEncoder::available(const SafetensorsModel& model) {
    return model.contains("model.visual.patch_embed.proj.weight") &&
           model.contains("model.visual.merger.linear_fc2.weight");
}

std::size_t VisionEncoder::weight_bytes() const noexcept { return impl_->arena_elems * 4; }

std::size_t VisionEncoder::workspace_bytes(std::int64_t tokens) noexcept {
    const std::size_t patches = std::size_t(tokens) * 4;
    return patches * (std::size_t(kPatchDim) + 3 * kHidden + kQkv + kMlp + 4 * 4 + 8 + 4) * 4 +
           patches * patches * 4 + std::size_t(tokens) * (kMerged + kOut) * 4 +
           std::size_t(tokens) * kOut * 2;
}

VisionEncoder::VisionEncoder(const SafetensorsModel& model) : impl_(std::make_unique<Impl>()) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Item {
        std::string name;
        std::vector<std::int64_t> shape;
        const float** dst;
        std::size_t offset = 0;
    };
    std::vector<Item> items;
    const std::string v = "model.visual.";
    items.push_back({v + "patch_embed.proj.weight", {kHidden, 3, 2, 16, 16}, &impl_->patch_w});
    items.push_back({v + "patch_embed.proj.bias", {kHidden}, &impl_->patch_b});
    items.push_back({v + "pos_embed.weight", {kPosSide * kPosSide, kHidden}, &impl_->pos});
    for (int l = 0; l < kDepth; ++l) {
        const std::string b = v + "blocks." + std::to_string(l) + ".";
        Block& blk          = impl_->blocks[l];
        items.push_back({b + "norm1.weight", {kHidden}, &blk.norm1_w});
        items.push_back({b + "norm1.bias", {kHidden}, &blk.norm1_b});
        items.push_back({b + "attn.qkv.weight", {kQkv, kHidden}, &blk.qkv_w});
        items.push_back({b + "attn.qkv.bias", {kQkv}, &blk.qkv_b});
        items.push_back({b + "attn.proj.weight", {kHidden, kHidden}, &blk.proj_w});
        items.push_back({b + "attn.proj.bias", {kHidden}, &blk.proj_b});
        items.push_back({b + "norm2.weight", {kHidden}, &blk.norm2_w});
        items.push_back({b + "norm2.bias", {kHidden}, &blk.norm2_b});
        items.push_back({b + "mlp.linear_fc1.weight", {kMlp, kHidden}, &blk.fc1_w});
        items.push_back({b + "mlp.linear_fc1.bias", {kMlp}, &blk.fc1_b});
        items.push_back({b + "mlp.linear_fc2.weight", {kHidden, kMlp}, &blk.fc2_w});
        items.push_back({b + "mlp.linear_fc2.bias", {kHidden}, &blk.fc2_b});
    }
    items.push_back({v + "merger.norm.weight", {kHidden}, &impl_->merger_norm_w});
    items.push_back({v + "merger.norm.bias", {kHidden}, &impl_->merger_norm_b});
    items.push_back({v + "merger.linear_fc1.weight", {kMerged, kMerged}, &impl_->merger_fc1_w});
    items.push_back({v + "merger.linear_fc1.bias", {kMerged}, &impl_->merger_fc1_b});
    items.push_back({v + "merger.linear_fc2.weight", {kOut, kMerged}, &impl_->merger_fc2_w});
    items.push_back({v + "merger.linear_fc2.bias", {kOut}, &impl_->merger_fc2_b});

    std::size_t total = 0;
    for (Item& item : items) {
        const auto ref = model.at(item.name);
        if (ref->dtype != "BF16" || ref->shape != item.shape) {
            throw std::runtime_error("vision: unexpected dtype or shape for " + item.name);
        }
        item.offset = total;
        // The two temporal slices of the patch embedding see the same frame: stored summed.
        const std::size_t elems =
            item.dst == &impl_->patch_w ? std::size_t(kHidden) * kPatchDim : std::size_t(ref->numel());
        total += (elems + 63) / 64 * 64;
    }
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl_->arena), total * sizeof(float)));
    impl_->arena_elems = total;

    std::vector<std::uint16_t> raw;
    std::vector<float> host;
    const auto widen = [](std::uint16_t bits) {
        const std::uint32_t u = std::uint32_t(bits) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (const Item& item : items) {
        const auto ref          = model.at(item.name);
        const std::size_t elems = std::size_t(ref->numel());
        raw.resize(elems);
        ref.file->read(*ref.tensor, raw.data());
        std::size_t out_elems = elems;
        if (item.dst == &impl_->patch_w) {
            out_elems = std::size_t(kHidden) * kPatchDim;
            host.resize(out_elems);
            for (int o = 0; o < kHidden; ++o) {
                for (int c = 0; c < 3; ++c) {
                    const std::uint16_t* src = raw.data() + (std::size_t(o) * 3 + std::size_t(c)) * 512;
                    float* dst = host.data() + std::size_t(o) * kPatchDim + std::size_t(c) * 256;
                    for (int i = 0; i < 256; ++i) dst[i] = widen(src[i]) + widen(src[256 + i]);
                }
            }
        } else {
            host.resize(elems);
            for (std::size_t i = 0; i < elems; ++i) host[i] = widen(raw[i]);
        }
        float* device = impl_->arena + item.offset;
        CUDA_CHECK(cudaMemcpy(device, host.data(), out_elems * sizeof(float), cudaMemcpyHostToDevice));
        *item.dst = device;
    }
    cublas_check(cublasCreate(&impl_->cublas), "cublasCreate");
    cublas_check(cublasSetMathMode(impl_->cublas, CUBLAS_TF32_TENSOR_OP_MATH), "cublasSetMathMode");
    spdlog::info("vision tower loaded: {:.2f} GiB FP32 weights in {:.1f}s",
                 double(total) * 4.0 / double(1ull << 30),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

VisionEncoder::~VisionEncoder() = default;

std::vector<std::uint16_t> VisionEncoder::encode(const image::PreparedImage& image,
                                                 cudaStream_t stream) {
    const int gh = image.grid_h(), gw = image.grid_w();
    if (gh < 2 || gw < 2 || gh % 2 != 0 || gw % 2 != 0 ||
        image.rgb.size() != std::size_t(image.width) * std::size_t(image.height) * 3) {
        throw std::invalid_argument("vision: malformed prepared image");
    }
    const std::int64_t P = std::int64_t(gh) * gw;
    const std::int64_t N = P / 4;

    // Host side: patches in 2x2 merge-block order, positions and position-embedding interpolation.
    std::vector<float> patches(std::size_t(P) * kPatchDim);
    std::vector<std::int32_t> positions(std::size_t(P) * 2);
    std::vector<std::int32_t> pos_idx(std::size_t(P) * 4);
    std::vector<float> pos_w(std::size_t(P) * 4);
    const auto coordinate = [](int index, int size) {
        return size <= 1 ? 0.0F : float(index) * float(kPosSide - 1) / float(size - 1);
    };
    std::size_t p = 0;
    for (int by = 0; by < gh / 2; ++by) {
        for (int bx = 0; bx < gw / 2; ++bx) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int ix = 0; ix < 2; ++ix, ++p) {
                    const int y = by * 2 + iy, x = bx * 2 + ix;
                    positions[p]                  = y;
                    positions[std::size_t(P) + p] = x;
                    const float yf = coordinate(y, gh), xf = coordinate(x, gw);
                    const int y0 = int(yf), x0 = int(xf);
                    const int y1 = std::min(y0 + 1, kPosSide - 1), x1 = std::min(x0 + 1, kPosSide - 1);
                    const float wy = yf - float(y0), wx = xf - float(x0);
                    pos_idx[p * 4 + 0] = y0 * kPosSide + x0;
                    pos_idx[p * 4 + 1] = y0 * kPosSide + x1;
                    pos_idx[p * 4 + 2] = y1 * kPosSide + x0;
                    pos_idx[p * 4 + 3] = y1 * kPosSide + x1;
                    pos_w[p * 4 + 0]   = (1 - wy) * (1 - wx);
                    pos_w[p * 4 + 1]   = (1 - wy) * wx;
                    pos_w[p * 4 + 2]   = wy * (1 - wx);
                    pos_w[p * 4 + 3]   = wy * wx;
                    float* dst = patches.data() + p * kPatchDim;
                    for (int py = 0; py < 16; ++py) {
                        const std::uint8_t* src =
                            image.rgb.data() +
                            (std::size_t(y * 16 + py) * std::size_t(image.width) + std::size_t(x * 16)) * 3;
                        for (int px = 0; px < 16; ++px) {
                            for (int c = 0; c < 3; ++c) {
                                dst[c * 256 + py * 16 + px] = float(src[px * 3 + c]) * (1.0F / 127.5F) - 1.0F;
                            }
                        }
                    }
                }
            }
        }
    }

    const cudaStream_t s = stream;
    cublas_check(cublasSetStream(impl_->cublas, s), "cublasSetStream");
    Scratch d_patches(std::size_t(P) * kPatchDim * 4);
    Scratch d_positions(std::size_t(P) * 2 * 4);
    Scratch d_pos_idx(std::size_t(P) * 4 * 4);
    Scratch d_pos_w(std::size_t(P) * 4 * 4);
    Scratch d_x(std::size_t(P) * kHidden * 4);
    Scratch d_h(std::size_t(P) * kHidden * 4);
    Scratch d_t(std::size_t(P) * kHidden * 4);
    Scratch d_qkv(std::size_t(P) * kQkv * 4);
    Scratch d_mlp(std::size_t(P) * kMlp * 4);
    Scratch d_scores(std::size_t(P) * std::size_t(P) * 4);
    Scratch d_m1(std::size_t(N) * kMerged * 4);
    Scratch d_out(std::size_t(N) * kOut * 4);
    Scratch d_out16(std::size_t(N) * kOut * 2);
    float* x      = d_x.as<float>();
    float* h      = d_h.as<float>();
    float* t      = d_t.as<float>();
    float* qkv    = d_qkv.as<float>();
    float* mlp    = d_mlp.as<float>();
    float* scores = d_scores.as<float>();

    CUDA_CHECK(cudaMemcpyAsync(d_patches.p, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_positions.p, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_idx.p, pos_idx.data(), pos_idx.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_w.p, pos_w.data(), pos_w.size() * 4, cudaMemcpyHostToDevice, s));

    const std::int64_t xh = P * kHidden;
    pos_embed_kernel<<<blocks_for(xh), 256, 0, s>>>(x, impl_->pos, d_pos_idx.as<std::int32_t>(),
                                                    d_pos_w.as<float>(), impl_->patch_b, xh);
    impl_->linear(d_patches.as<float>(), P, kPatchDim, impl_->patch_w, kHidden, x, 1.0F);

    const float zero = 0.0F, one = 1.0F;
    const float scale = 1.0F / std::sqrt(float(kHeadDim));
    for (int l = 0; l < kDepth; ++l) {
        const Block& b = impl_->blocks[l];
        layer_norm_kernel<<<unsigned(P), 256, 0, s>>>(x, b.norm1_w, b.norm1_b, h, kHidden, kLnEps);
        impl_->linear(h, P, kHidden, b.qkv_w, kQkv, qkv);
        bias_act_kernel<<<blocks_for(P * kQkv), 256, 0, s>>>(qkv, b.qkv_b, P * kQkv, kQkv, 0);
        rope_kernel<<<blocks_for(P * 2 * kHeads * (kHeadDim / 2)), 256, 0, s>>>(
            qkv, d_positions.as<std::int32_t>(), P);
        // qkv row-major [P][3456] is a column-major [3456][P] matrix; a head's q/k/v are 72-row
        // sub-matrices of it. scores(j, i) = scale * k_j . q_i, so column i holds query i's logits.
        for (int head = 0; head < kHeads; ++head) {
            const float* q  = qkv + head * kHeadDim;
            const float* k  = qkv + kHidden + head * kHeadDim;
            const float* vv = qkv + 2 * kHidden + head * kHeadDim;
            cublas_check(cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, int(P), int(P), kHeadDim,
                                     &scale, k, kQkv, q, kQkv, &zero, scores, int(P)),
                         "attention scores");
            softmax_columns_kernel<<<unsigned(P), 256, 0, s>>>(scores, int(P));
            cublas_check(cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDim, int(P), int(P),
                                     &one, vv, kQkv, scores, int(P), &zero, h + head * kHeadDim, kHidden),
                         "attention values");
        }
        impl_->linear(h, P, kHidden, b.proj_w, kHidden, t);
        residual_bias_kernel<<<blocks_for(xh), 256, 0, s>>>(x, t, b.proj_b, xh, kHidden);

        layer_norm_kernel<<<unsigned(P), 256, 0, s>>>(x, b.norm2_w, b.norm2_b, h, kHidden, kLnEps);
        impl_->linear(h, P, kHidden, b.fc1_w, kMlp, mlp);
        bias_act_kernel<<<blocks_for(P * kMlp), 256, 0, s>>>(mlp, b.fc1_b, P * kMlp, kMlp, 1);
        impl_->linear(mlp, P, kMlp, b.fc2_w, kHidden, t);
        residual_bias_kernel<<<blocks_for(xh), 256, 0, s>>>(x, t, b.fc2_b, xh, kHidden);
    }

    // Merger: LayerNorm, concatenate each 2x2 block (4 consecutive rows), MLP to the LM width.
    layer_norm_kernel<<<unsigned(P), 256, 0, s>>>(x, impl_->merger_norm_w, impl_->merger_norm_b, h,
                                                  kHidden, kLnEps);
    impl_->linear(h, N, kMerged, impl_->merger_fc1_w, kMerged, d_m1.as<float>());
    bias_act_kernel<<<blocks_for(N * kMerged), 256, 0, s>>>(d_m1.as<float>(), impl_->merger_fc1_b,
                                                            N * kMerged, kMerged, 2);
    impl_->linear(d_m1.as<float>(), N, kMerged, impl_->merger_fc2_w, kOut, d_out.as<float>());
    bias_act_kernel<<<blocks_for(N * kOut), 256, 0, s>>>(d_out.as<float>(), impl_->merger_fc2_b,
                                                         N * kOut, kOut, 0);
    to_bf16_kernel<<<blocks_for(N * kOut), 256, 0, s>>>(d_out.as<float>(),
                                                        d_out16.as<__nv_bfloat16>(), N * kOut);
    CUDA_CHECK(cudaGetLastError());
    std::vector<std::uint16_t> out(std::size_t(N) * kOut);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out16.p, out.size() * 2, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}

} // namespace qwengine::model
