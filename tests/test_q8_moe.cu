// GPU kernel tests for GGUF Q8_0 routed experts (int8 codes, one F16 scale per block of 32
// columns): decode/verify and prefill MoE kernels against an FP64 CPU oracle. The kernels multiply
// each block in exact integer form and scale its FP32 partial sum, so the only error sources are
// FP32 accumulation and the BF16 rounding of the up and (prefill) down outputs.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257

// Only experts [0, kActive) carry weights; the router logits keep the rest out of the top-8, so the
// test needs 24/256 of the expert memory.
constexpr int kActive = 24;

double code_value(std::uint8_t byte) { return double(static_cast<std::int8_t>(byte)); }
double f16_value(std::uint16_t bits) { return double(__half2float(__ushort_as_half(bits))); }

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }
double round_bf16(double x) { return bf16_to_f64(__float2bfloat16(float(x))); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_q8_moe() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> code_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const std::size_t w13_exp = std::size_t(2 * kI) * kH;  // bytes per expert
    const std::size_t w2_exp  = std::size_t(kH) * kI;
    std::vector<std::uint8_t> h_w13(kActive * w13_exp), h_w2(kActive * w2_exp);
    // One F16 scale per (row, block of 32 columns).
    constexpr int kB13 = kH / 32, kB2 = kI / 32;
    std::vector<std::uint16_t> h_s13(std::size_t(kActive) * 2 * kI * kB13);
    std::vector<std::uint16_t> h_s2(std::size_t(kActive) * kH * kB2);
    // Every int8 code, -128 included.
    for (auto& c : h_w13) c = std::uint8_t(code_dist(rng));
    for (auto& c : h_w2) c = std::uint8_t(code_dist(rng));
    // Distinct scales per block (with full F16 mantissas) so a block- or row-index mistake shows up.
    auto f16_bits = [](float v) { return __half_as_ushort(__float2half(v)); };
    for (auto& s : h_s13) s = f16_bits(0.0004f * (1.0f + 0.9f * fdist(rng)));
    for (auto& s : h_s2) s = f16_bits(0.0008f * (1.0f + 0.9f * fdist(rng)));

    DeviceBuffer d_w13(h_w13.size()), d_w2(h_w2.size());
    DeviceBuffer d_s13(h_s13.size() * sizeof(std::uint16_t)), d_s2(h_s2.size() * sizeof(std::uint16_t));
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), h_w13.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s13.p, h_s13.data(), h_s13.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2.p, h_s2.data(), h_s2.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.q8        = true;
    exp.w13       = static_cast<const std::uint8_t*>(d_w13.p);
    exp.w13_scale = static_cast<const std::uint8_t*>(d_s13.p);
    exp.w2        = static_cast<const std::uint8_t*>(d_w2.p);
    exp.w2_scale  = static_cast<const std::uint8_t*>(d_s2.p);

    constexpr int kMaxT = 700;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    auto run_case = [&](int T, bool check_decode, bool shared_route) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActive; ++e) {
                // shared_route: every token picks the same experts (exercises the decode kernels'
                // multi-token-per-expert masks); otherwise routes differ per token.
                h_router[std::size_t(t) * kRld + e] =
                    shared_route ? float((e * 7) % kActive) * 0.3f + 0.01f * float(t)
                                 : fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws, nullptr);
        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_X_dec;
        if (check_decode) {
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false, nullptr);
            moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    false, nullptr);
            h_X_dec.resize(h_X0.size());
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int> check_tokens = {0};
        if (T > 1) check_tokens.push_back(T - 1);
        if (T > 2) check_tokens.push_back(T / 2);
        double max_rel_pre = 0.0, max_rel_dec = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            // y_dec keeps the expert outputs in FP64 (decode path, FP32 on the GPU); y_pre rounds
            // every expert's down output to BF16 before the weighted sum, as the prefill path does.
            std::vector<double> y_dec(kH), y_pre(kH);
            for (int h = 0; h < kH; ++h) y_dec[h] = y_pre[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < kTopK; ++k) {
                const int e = order[k];
                require(e < kActive, "router picked an expert without weights");
                const double wk = probs[e] / wsum;
                const std::uint8_t* w13_e = h_w13.data() + std::size_t(e) * w13_exp;
                std::vector<double> act(kI);
                for (int i = 0; i < kI; ++i) {
                    const std::uint8_t* rg = w13_e + std::size_t(2 * i) * kH;
                    const std::uint8_t* ru = rg + kH;
                    const std::uint16_t* sg = h_s13.data() + (std::size_t(e) * 2 * kI + 2 * i) * kB13;
                    const std::uint16_t* su = sg + kB13;
                    double acc_g = 0.0, acc_u = 0.0;
                    for (int c = 0; c < kH; ++c) {
                        const double xv = bf16_to_f64(h_x[std::size_t(t) * kH + c]);
                        acc_g += code_value(rg[c]) * f16_value(sg[c / 32]) * xv;
                        acc_u += code_value(ru[c]) * f16_value(su[c / 32]) * xv;
                    }
                    act[i] = round_bf16(silu(acc_g) * acc_u);
                }
                const std::uint8_t* w2_e = h_w2.data() + std::size_t(e) * w2_exp;
                for (int h = 0; h < kH; ++h) {
                    const std::uint8_t* r2 = w2_e + std::size_t(h) * kI;
                    const std::uint16_t* s2 = h_s2.data() + (std::size_t(e) * kH + h) * kB2;
                    double acc = 0.0;
                    for (int c = 0; c < kI; ++c) acc += code_value(r2[c]) * f16_value(s2[c / 32]) * act[c];
                    y_dec[h] += wk * acc;
                    y_pre[h] += wk * round_bf16(acc);
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, ref_pre_sq = 0.0, ref_dec_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    const double ref_pre = double(h_X0[idx]) + inj_s * y_pre[h];
                    const double ref_dec = double(h_X0[idx]) + inj_s * y_dec[h];
                    const double vp      = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref_pre) * (vp - ref_pre);
                    ref_pre_sq += ref_pre * ref_pre;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref_dec) * (vd - ref_dec);
                        ref_dec_sq += ref_dec * ref_dec;
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_pre_sq));
            if (check_decode) max_rel_dec = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_dec_sq));
        }
        std::cout << "  Q8 MoE T=" << T << (shared_route ? " (shared route)" : "")
                  << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) std::cout << " decode_rel_rmse=" << max_rel_dec;
        std::cout << "\n";
        // BF16 rounding of the up activations and (prefill) down outputs is in the oracle; what is
        // left is FP32 summation order and the occasional 1-ulp BF16 rounding flip it causes.
        require(max_rel_pre < 2e-3, "Q8 MoE prefill relative RMSE too large");
        if (check_decode) require(max_rel_dec < 2e-3, "Q8 MoE decode relative RMSE too large");
    };

    run_case(1, true, false);
    run_case(3, true, false);
    run_case(4, true, true);
    run_case(8, true, false);
    run_case(8, true, true);
    run_case(35, false, false);
    run_case(512, false, false);  // largest 32-row-tile prefill
    run_case(700, false, false);  // 128-row-tile prefill
}

}  // namespace

int main() {
    try {
        std::size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        std::cout << "  free VRAM " << (free_b >> 20) << " MiB\n";
        test_q8_moe();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_q8_moe: OK\n";
    return 0;
}
