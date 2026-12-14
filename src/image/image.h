// Image input for the Qwen4 vision tower (CPU, CUDA-free): encoded image bytes (PNG, JPEG, GIF,
// BMP) -> the resized RGB pixels the reference image processor produces (smart_resize to multiples
// of 32 pixels + antialiased bicubic), the patch grid and a content identity for prefix reuse.
//
// One language-model token covers a 2x2 block of 16x16-pixel patches (32x32 pixels).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine::image {

inline constexpr int kPatch       = 16;
inline constexpr int kMerge       = 2;
inline constexpr int kFactor      = kPatch * kMerge; // 32 pixels per token side
inline constexpr int kMinTokens   = 64;              // reference min_pixels 65536
inline constexpr int kReferenceMaxTokens = 16384;    // reference max_pixels 16777216

struct Limits {
    // Per image; larger images are resized down to fit (the reference processor's max_pixels is
    // max_tokens * 1024).
    int max_tokens                  = 4096;
    int max_side                    = 16384;                 // source pixels per side
    std::int64_t max_source_pixels  = std::int64_t(1) << 26; // decoded before any reduction
};

// A malformed or unsupported image; what() is the client-facing message.
struct Error : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct PreparedImage {
    int width = 0, height = 0;               // resized pixels; multiples of 32
    int source_width = 0, source_height = 0; // as decoded
    std::vector<std::uint8_t> rgb;           // [height][width][3]
    std::uint64_t hash = 0;                  // of width, height and rgb

    [[nodiscard]] int grid_h() const { return height / kPatch; }
    [[nodiscard]] int grid_w() const { return width / kPatch; }
    [[nodiscard]] int patches() const { return grid_h() * grid_w(); }
    [[nodiscard]] int tokens() const { return patches() / (kMerge * kMerge); }
};

// Qwen2VL-style smart_resize: (height, width) -> multiples of 32 within [64, max_tokens] tokens,
// aspect ratio approximately kept. Throws Error for aspect ratios above 200.
[[nodiscard]] std::pair<int, int> smart_resize(int height, int width, int max_tokens);

// Standard base64 (RFC 4648 alphabet, also URL-safe); ASCII whitespace is skipped, padding optional.
[[nodiscard]] std::vector<std::uint8_t> decode_base64(std::string_view text);

// "data:[<media type>];base64,<data>" -> the encoded file bytes. The media type is ignored.
[[nodiscard]] std::vector<std::uint8_t> decode_data_uri(std::string_view uri);

// PNG, JPEG, GIF (first frame) or BMP bytes -> preprocessed image. Transparency is composited
// onto white (as transformers' convert_to_rgb). Throws Error.
[[nodiscard]] PreparedImage prepare(std::span<const std::uint8_t> bytes, const Limits& limits = {});

// Antialiased bicubic resize of [height][width][3] bytes (torchvision antialias=True semantics).
[[nodiscard]] std::vector<std::uint8_t> resize_bicubic(std::span<const std::uint8_t> rgb,
                                                       int height, int width, int out_height,
                                                       int out_width);

} // namespace qwengine::image
