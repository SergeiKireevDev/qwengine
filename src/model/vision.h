// Qwen4 vision tower (ViT, 27 blocks, hidden 1152, 2-D RoPE, 2x2 patch merger -> 2048):
// a preprocessed image -> one LM-input embedding per image token.
// Forward structure follows cinference:src/models/common/qwen/vision/vision.cpp (Apache-2.0, see
// NOTICE). FP32 activations and weights; matrix products through cuBLAS (TF32 tensor cores).
#pragma once

#include "core/safetensors.h"
#include "image/image.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwengine::model {

class VisionEncoder {
public:
    [[nodiscard]] static bool available(const SafetensorsModel& model);

    // Loads model.visual.* (BF16 in the checkpoint) as FP32 device weights.
    explicit VisionEncoder(const SafetensorsModel& model);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // BF16 bits [image.tokens()][2048], row t = embedding of image token t. Blocks on `stream`.
    [[nodiscard]] std::vector<std::uint16_t> encode(const image::PreparedImage& image,
                                                    cudaStream_t stream);

    [[nodiscard]] std::size_t weight_bytes() const noexcept;
    // Peak transient device bytes of encode() for an image of `tokens` tokens.
    [[nodiscard]] static std::size_t workspace_bytes(std::int64_t tokens) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwengine::model
