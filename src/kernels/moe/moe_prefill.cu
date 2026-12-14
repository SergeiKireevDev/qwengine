// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, on-the-fly NVFP4 decoding into BF16 MMA tiles,
//   separate gate/up scale_2 per expert, standard SwiGLU, fused shared-expert + 4-stream GR write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    return float2_from_e4m3x2(u);
}

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

int moe_tile_rows(int T) { return T <= 512 ? 32 : 128; }

int moe_max_tiles_for(int T, int tr) { return kExperts + (T * kTopK) / tr; }

int moe_tiles_capacity(int max_T) {
    return std::max(moe_max_tiles_for(std::min(max_T, 512), 32), moe_max_tiles_for(max_T, 128));
}

// ------------------------------------------------------------------------------------- router

__global__ void prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sum;

    int sel_e[kTopK];
    float sel_w[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int be = kExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (p[i] > best || (p[i] == best && id < be)) {
                best = p[i];
                be = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == be) p[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            idx[static_cast<std::size_t>(t) * kTopK + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * kTopK + k] = sel_w[k] * inv_w;
            atomicAdd(counts + sel_e[k], 1);
        }
    }
}

__global__ void __launch_bounds__(1024)
prefill_route_kernel(const int* __restrict__ idx, int T, int TR, MoePrefillWorkspace w) {
    __shared__ int offs[kExperts], tile0[kExperts + 1], cursor[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int o = 0, tl = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int c = w.counts[e];
            offs[e] = o;
            tile0[e] = tl;
            o += c;
            tl += (c + TR - 1) / TR;
        }
        tile0[kExperts] = tl;
        *w.tiles_n = tl;
    }
    if (tid < kExperts) cursor[tid] = 0;
    __syncthreads();
    if (tid < kExperts) {
        const int c = w.counts[tid];
        for (int i = 0; i * TR < c; ++i) {
            w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
        }
    }
    for (int p = tid; p < T * kTopK; p += static_cast<int>(blockDim.x)) {
        const int e = idx[p];
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        w.pair_token[pos] = p / kTopK;
        w.pair_dst[pos] = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

__device__ __forceinline__ std::uint32_t bf16x2_from_e4m3x2(std::uint32_t v) {
    const float2 f = e4m3x2_to_float2(static_cast<std::uint16_t>(v));
    const __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<const std::uint32_t*>(&b);
}

// Two int8 codes (low 16 bits of v) -> BF16x2: the FP32 of a small integer has at most 7 mantissa
// bits, so its upper 16 bits are the exact BF16.
__device__ __forceinline__ std::uint32_t bf16x2_from_s8x2(std::uint32_t v) {
    const float lo = static_cast<float>(static_cast<int>(static_cast<std::int8_t>(v)));
    const float hi = static_cast<float>(static_cast<int>(static_cast<std::int8_t>(v >> 8)));
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

// Routed-expert weight formats (template parameter FMT).
constexpr int kNvfp4 = 0;  // packed E2M1 nibbles + E4M3 scale per 16 + FP32 factor per expert
constexpr int kFp8   = 1;  // E4M3 codes + FP32 multiplier per row
constexpr int kQ8    = 2;  // GGUF Q8_0: int8 codes + F16 scale per block of 32 along the row

// One-byte formats (FP8, Q8): a staged weight chunk covers 64 K-columns (one BK step) instead of
// 128 and keeps the same 64-byte row footprint. Only NVFP4 stages its block scales in shared
// memory: FP8 has none, and the Q8 F16 block scales (K/16 bytes per row, like the NVFP4 ones) are
// read from global memory one BK step ahead, since staging them would exceed the 99 KiB limit.
template <int K, int TM, int FMT>
struct Cfg {
    static constexpr int CODE_ROW = FMT == kNvfp4 ? K / 2 : K;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = FMT == kNvfp4 ? 128 : 64;
    static constexpr int R = WK / BK;   // 2 (NVFP4) or 1
    static constexpr int KC = K / WK;   // NVFP4: 16 (Up) or 4 (Down); one-byte formats: 32 or 8
    static constexpr int WS = TM <= 32 ? 6 : (FMT == kNvfp4 ? 3 : 4);
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = FMT == kNvfp4 ? WK / 2 : WK;  // 64 bytes per row per chunk
    static constexpr int WSTRIDE = WCODE + 16; // 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = FMT == kNvfp4 ? TN * SCALE_ROW : 0;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down); FP8: row scales
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down); FP8: unused
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

// Q8: per (token-row tile, 32-column block) the exact integer products are accumulated in FP32 and
// scaled by the block's F16 scale of each weight row before joining acc. sq[blk][nt][j] is the
// scale of weight row (2c + j) of n-tile nt for block blk of this BK step.
template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step_q8(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                            const unsigned (&b)[BK / 16][2][2],
                                            const float (&sq)[BK / 32][2][2], int lane,
                                            After&& after) {
#pragma unroll
    for (int blk = 0; blk < BK / 32; ++blk) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            unsigned a0[4], a1[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), (2 * blk) * 2 + (lane >> 4))));
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15),
                                               (2 * blk + 1) * 2 + (lane >> 4))));
            float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
            mma_bf16(t0, a0, b[2 * blk][0][0], b[2 * blk][0][1]);
            mma_bf16(t1, a0, b[2 * blk][1][0], b[2 * blk][1][1]);
            mma_bf16(t0, a1, b[2 * blk + 1][0][0], b[2 * blk + 1][0][1]);
            mma_bf16(t1, a1, b[2 * blk + 1][1][0], b[2 * blk + 1][1][1]);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc[mt][0][v] = fmaf(t0[v], sq[blk][0][v & 1], acc[mt][0][v]);
                acc[mt][1][v] = fmaf(t1[v], sq[blk][1][v & 1], acc[mt][1][v]);
            }
        }
        after(2 * blk);
        after(2 * blk + 1);
    }
}

template <Mode MODE, int K, int TM, int FMT>
__global__ void __launch_bounds__(NT, 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM, FMT>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        FMT == kFp8 ? nullptr
                    : g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    const std::uint16_t* arow[TM / 32];
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < TM / 32; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            cp_async16(ws + row * C::WSTRIDE + ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    if constexpr (FMT == kNvfp4) {
        for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
            cp_async4(sc_smem + id * 4,
                      scale_tile +
                          (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                          (id * 4) % C::SCALE_ROW);
        }
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    // FP8: per-row multipliers are read in the epilogue instead.
    const float f0 = FMT != kNvfp4 ? 1.f : __ldg(g.factors0 + e);
    const float f1 = FMT != kNvfp4 ? 1.f : (MODE == Mode::Up ? __ldg(g.factors1 + e) : f0);
    const float* row_scale_tile =
        FMT == kFp8 ? g.factors0 + (static_cast<std::int64_t>(e) * NE + n0) : nullptr;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_of = [&](int ks, __nv_bfloat162 (&sc)[2][4]) {
        if constexpr (FMT == kNvfp4) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const std::uint32_t s4 = *reinterpret_cast<const std::uint32_t*>(
                    sc_smem + row * C::SCALE_ROW + ks * 4);
                const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
                const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
                sc[nt][0] = __float2bfloat162_rn(lo.x);
                sc[nt][1] = __float2bfloat162_rn(lo.y);
                sc[nt][2] = __float2bfloat162_rn(hi.x);
                sc[nt][3] = __float2bfloat162_rn(hi.y);
            }
        }
    };
    // Q8 block scales of BK step ks for this lane's two output weight rows per n-tile.
    auto q8_scales_of = [&](int ks, float (&sq)[BK / 32][2][2]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = warp * 16 + nt * 8 + 2 * c + j;
                const std::uint32_t s2 = __ldg(reinterpret_cast<const std::uint32_t*>(
                    scale_tile + static_cast<std::int64_t>(row) * C::SCALE_ROW + ks * 4));
                sq[0][nt][j] = __half2float(__ushort_as_half(static_cast<unsigned short>(s2)));
                sq[1][nt][j] = __half2float(__ushort_as_half(static_cast<unsigned short>(s2 >> 16)));
            }
        }
    };
    // Native Blackwell NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const __nv_bfloat162 (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
        if constexpr (FMT == kQ8) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const unsigned char* wp = ws + row * C::WSTRIDE + kc;
                const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(wp + 2 * c);
                const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(wp + 8 + 2 * c);
                b[kk][nt][0] = bf16x2_from_s8x2(p0);
                b[kk][nt][1] = bf16x2_from_s8x2(p1);
                asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
            }
        } else if constexpr (FMT == kFp8) {
            // 16 E4M3 codes per (row, kk): this lane's pairs are bytes [2c, 2c+1] and [8+2c, 9+2c].
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const unsigned char* wp = ws + row * C::WSTRIDE + kc;
                const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(wp + 2 * c);
                const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(wp + 8 + 2 * c);
                b[kk][nt][0] = bf16x2_from_e4m3x2(p0);
                b[kk][nt][1] = bf16x2_from_e4m3x2(p1);
                asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const __nv_bfloat162 s = sc[nt][kk];
                const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
                std::uint32_t h0, h1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
                h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
#else
                const std::uint32_t two_bytes = detail::prmt_b32(
                    wd.x, wd.y,
                    static_cast<std::uint32_t>(c) | (static_cast<std::uint32_t>(c + 4) << 4));
                bf16x2_from_e2m1x2_pair_sw(two_bytes, h0, h1);
#endif
                const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
                const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
                b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
                b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
                asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
            }
        }
    };

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
    float sq_cur[BK / 32][2][2], sq_next[BK / 32][2][2];
    if constexpr (FMT == kQ8) q8_scales_of(0, sq_cur);
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            __nv_bfloat162 sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        __nv_bfloat162 scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        if constexpr (FMT == kQ8) {
            if (more) q8_scales_of(ks + 1, sq_next);
            const auto& sq = sq_cur;
            switch (mact) {
            case 1: if constexpr (1 <= TM / 16) mma_step_q8<1, TM>(acc, A, bcur, sq, lane, after); break;
            case 2: if constexpr (2 <= TM / 16) mma_step_q8<2, TM>(acc, A, bcur, sq, lane, after); break;
            case 3: if constexpr (3 <= TM / 16) mma_step_q8<3, TM>(acc, A, bcur, sq, lane, after); break;
            case 4: if constexpr (4 <= TM / 16) mma_step_q8<4, TM>(acc, A, bcur, sq, lane, after); break;
            case 5: if constexpr (5 <= TM / 16) mma_step_q8<5, TM>(acc, A, bcur, sq, lane, after); break;
            case 6: if constexpr (6 <= TM / 16) mma_step_q8<6, TM>(acc, A, bcur, sq, lane, after); break;
            case 7: if constexpr (7 <= TM / 16) mma_step_q8<7, TM>(acc, A, bcur, sq, lane, after); break;
            default: mma_step_q8<TM / 16, TM>(acc, A, bcur, sq, lane, after); break;
            }
#pragma unroll
            for (int blk = 0; blk < BK / 32; ++blk)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    sq_cur[blk][nt][0] = sq_next[blk][nt][0];
                    sq_cur[blk][nt][1] = sq_next[blk][nt][1];
                }
        } else {
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                float c0 = acc[mt][nt][2 * half] * f0;
                float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (FMT == kFp8) {
                    c0 *= __ldg(row_scale_tile + cl);
                    c1 *= __ldg(row_scale_tile + cl + 1);
                }
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM, int FMT>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM, FMT>::SMEM;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_kernel<MODE, K, TM, FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    wgemm_kernel<MODE, K, TM, FMT><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
__global__ void __launch_bounds__(kHidden / 4)
prefill_combine_gr_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          float* __restrict__ X) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);  // 0..511, owns channels 4c..4c+3
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint2 d = down[(static_cast<std::size_t>(t) * kTopK + k) * (kHidden / 4) + c];
        const float wk = wts[static_cast<std::size_t>(t) * kTopK + k];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
    }
    if (y_shared != nullptr) {
        const float4 ys =
            *reinterpret_cast<const float4*>(y_shared + static_cast<std::size_t>(t) * kHidden + 4 * c);
        acc[0] += ys.x;
        acc[1] += ys.y;
        acc[2] += ys.z;
        acc[3] += ys.w;
    }
    const float4 g = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float4* dst = reinterpret_cast<float4*>(
            X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kHidden + 4 * c);
        float4 xv = *dst;
        xv.x = fmaf(gs[s], acc[0], xv.x);
        xv.y = fmaf(gs[s], acc[1], xv.y);
        xv.z = fmaf(gs[s], acc[2], xv.z);
        xv.w = fmaf(gs[s], acc[3], xv.w);
        *dst = xv;
    }
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // idx
    off = align_up<256>(off + sizeof(float) * pairs);                        // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);              // counts
    off = align_up<256>(off + sizeof(std::int32_t));                         // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                         // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);      // down
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 cudaEvent_t y_shared_ready) {
    if (T <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                         ws.wts, ws.counts);
    CUDA_CHECK(cudaGetLastError());
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    prefill_route_kernel<<<1, 1024, 0, stream>>>(ws.idx, T, tm, ws);
    CUDA_CHECK(cudaGetLastError());

    GemmArgs up_args;
    up_args.codes = experts.w13;
    up_args.scales = experts.w13_scale;
    up_args.factors0 = experts.fp8 ? experts.w13_row_scale : experts.w13_gate_factor;
    up_args.factors1 = experts.fp8 ? nullptr : experts.w13_up_factor;
    up_args.a = reinterpret_cast<const std::uint16_t*>(x);
    up_args.w = ws;
    up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
    const int up_grid = (2 * kInter / TN) * max_tiles;
    if (experts.q8) {
        if (tm == 32) launch_wgemm<Mode::Up, kHidden, 32, kQ8>(up_args, up_grid, stream);
        else launch_wgemm<Mode::Up, kHidden, 128, kQ8>(up_args, up_grid, stream);
    } else if (experts.fp8) {
        if (tm == 32) launch_wgemm<Mode::Up, kHidden, 32, kFp8>(up_args, up_grid, stream);
        else launch_wgemm<Mode::Up, kHidden, 128, kFp8>(up_args, up_grid, stream);
    } else if (tm == 32) {
        launch_wgemm<Mode::Up, kHidden, 32, kNvfp4>(up_args, up_grid, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 128, kNvfp4>(up_args, up_grid, stream);
    }

    GemmArgs dn_args;
    dn_args.codes = experts.w2;
    dn_args.scales = experts.w2_scale;
    dn_args.factors0 = experts.fp8 ? experts.w2_row_scale : experts.w2_factor;
    dn_args.factors1 = experts.fp8 ? nullptr : experts.w2_factor;
    dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w = ws;
    dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
    const int dn_grid = (kHidden / TN) * max_tiles;
    if (experts.q8) {
        if (tm == 32) launch_wgemm<Mode::Down, kInter, 32, kQ8>(dn_args, dn_grid, stream);
        else launch_wgemm<Mode::Down, kInter, 128, kQ8>(dn_args, dn_grid, stream);
    } else if (experts.fp8) {
        if (tm == 32) launch_wgemm<Mode::Down, kInter, 32, kFp8>(dn_args, dn_grid, stream);
        else launch_wgemm<Mode::Down, kInter, 128, kFp8>(dn_args, dn_grid, stream);
    } else if (tm == 32) {
        launch_wgemm<Mode::Down, kInter, 32, kNvfp4>(dn_args, dn_grid, stream);
    } else {
        launch_wgemm<Mode::Down, kInter, 128, kNvfp4>(dn_args, dn_grid, stream);
    }

    if (y_shared_ready != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, y_shared_ready, 0));
    }
    prefill_combine_gr_kernel<<<T, kHidden / 4, 0, stream>>>(
        reinterpret_cast<const uint2*>(ws.down), ws.wts, y_shared, inj, X);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
