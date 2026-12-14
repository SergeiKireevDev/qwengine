// Image decoding and Qwen4 vision preprocessing.
// The antialiased bicubic resize is adapted from
// cinference:src/models/common/frontend/image_transform.cpp (Apache-2.0, see NOTICE).
#include "image/image.h"

#include <stb/stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>

namespace qwengine::image {
namespace {

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output) + 1);
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        const std::size_t first                    = out.weights.size();
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw Error("image resize produced zero weights"); }
        for (std::size_t i = first; i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

std::uint8_t to_pixel(float value) {
    return static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::nearbyint(value)), 0, 255));
}

std::uint64_t fnv1a(std::uint64_t hash, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    // 8 bytes per step (multiply-xor); the tail byte-wise.
    std::size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        std::uint64_t word;
        std::memcpy(&word, p + i, 8);
        hash = (hash ^ word) * 0x100000001B3ull;
        hash ^= hash >> 29;
    }
    for (; i < bytes; ++i) hash = (hash ^ p[i]) * 0x100000001B3ull;
    return hash;
}

bool starts_with_nocase(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        char c = text[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix[i]) return false;
    }
    return true;
}

} // namespace

std::pair<int, int> smart_resize(int height, int width, int max_tokens) {
    if (height < 1 || width < 1) throw Error("image has no pixels");
    if (std::max(height, width) / std::min(height, width) > 200) {
        throw Error("image aspect ratio must be at most 200");
    }
    max_tokens                    = std::clamp(max_tokens, kMinTokens, kReferenceMaxTokens);
    const double factor           = kFactor;
    const std::int64_t min_pixels = std::int64_t(kMinTokens) * kFactor * kFactor;
    const std::int64_t max_pixels = std::int64_t(max_tokens) * kFactor * kFactor;
    // Python round(): half to even, which std::nearbyint gives in the default rounding mode.
    auto h_bar = std::max<std::int64_t>(kFactor, std::int64_t(std::nearbyint(height / factor)) * kFactor);
    auto w_bar = std::max<std::int64_t>(kFactor, std::int64_t(std::nearbyint(width / factor)) * kFactor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(double(height) * double(width) / double(max_pixels));
        h_bar = std::max<std::int64_t>(kFactor, std::int64_t(std::floor(height / beta / factor)) * kFactor);
        w_bar = std::max<std::int64_t>(kFactor, std::int64_t(std::floor(width / beta / factor)) * kFactor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (double(height) * double(width)));
        h_bar = std::int64_t(std::ceil(height * beta / factor)) * kFactor;
        w_bar = std::int64_t(std::ceil(width * beta / factor)) * kFactor;
    }
    return {static_cast<int>(h_bar), static_cast<int>(w_bar)};
}

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    std::vector<std::uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t buffer = 0;
    int bits             = 0;
    bool padded          = false;
    for (const char ch : text) {
        int value;
        if (ch >= 'A' && ch <= 'Z') value = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') value = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') value = ch - '0' + 52;
        else if (ch == '+' || ch == '-') value = 62;
        else if (ch == '/' || ch == '_') value = 63;
        else if (ch == '=') { padded = true; continue; }
        else if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        else throw Error("image data is not valid base64");
        if (padded) throw Error("image data is not valid base64");
        buffer = (buffer << 6) | static_cast<std::uint32_t>(value);
        bits  += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((buffer >> bits) & 0xFFu));
        }
    }
    return out;
}

std::vector<std::uint8_t> decode_data_uri(std::string_view uri) {
    if (!starts_with_nocase(uri, "data:")) {
        throw Error("image_url must be a base64 data: URI (remote URLs are not fetched)");
    }
    const auto comma = uri.find(',');
    if (comma == std::string_view::npos) throw Error("malformed data: URI");
    const std::string_view header = uri.substr(5, comma - 5);
    bool base64                   = false;
    for (std::size_t i = 0; i < header.size();) {
        const auto next               = std::min(header.find(';', i), header.size());
        const std::string_view field = header.substr(i, next - i);
        if (field.size() == 6 && starts_with_nocase(field, "base64")) base64 = true;
        i = next + 1;
    }
    if (!base64) throw Error("image data: URI must be base64-encoded");
    return decode_base64(uri.substr(comma + 1));
}

std::vector<std::uint8_t> resize_bicubic(std::span<const std::uint8_t> rgb, int height, int width,
                                         int out_height, int out_width) {
    if (rgb.size() != std::size_t(height) * std::size_t(width) * 3) {
        throw std::invalid_argument("resize_bicubic: size mismatch");
    }
    if (height == out_height && width == out_width) {
        return std::vector<std::uint8_t>(rgb.begin(), rgb.end());
    }
    const Coefficients horizontal = coefficients(width, out_width);
    const Coefficients vertical   = coefficients(height, out_height);
    std::vector<std::uint8_t> temp(std::size_t(height) * std::size_t(out_width) * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            const int first = horizontal.offsets[std::size_t(x)];
            const int last  = horizontal.offsets[std::size_t(x) + 1];
            std::array<float, 3> value{0.0F, 0.0F, 0.0F};
            const std::uint8_t* source =
                rgb.data() + (std::size_t(y) * std::size_t(width) +
                              std::size_t(horizontal.starts[std::size_t(x)])) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                const float weight = horizontal.weights[std::size_t(i)];
                value[0] += weight * float(source[0]);
                value[1] += weight * float(source[1]);
                value[2] += weight * float(source[2]);
            }
            std::uint8_t* destination =
                temp.data() + (std::size_t(y) * std::size_t(out_width) + std::size_t(x)) * 3;
            for (std::size_t c = 0; c < 3; ++c) destination[c] = to_pixel(value[c]);
        }
    }
    std::vector<std::uint8_t> out(std::size_t(out_height) * std::size_t(out_width) * 3);
    const std::size_t row = std::size_t(out_width) * 3;
    std::vector<float> accumulator(row);
    for (int y = 0; y < out_height; ++y) {
        const int first = vertical.offsets[std::size_t(y)];
        const int last  = vertical.offsets[std::size_t(y) + 1];
        std::fill(accumulator.begin(), accumulator.end(), 0.0F);
        const std::uint8_t* source = temp.data() + std::size_t(vertical.starts[std::size_t(y)]) * row;
        for (int i = first; i < last; ++i, source += row) {
            const float weight = vertical.weights[std::size_t(i)];
            for (std::size_t j = 0; j < row; ++j) accumulator[j] += weight * float(source[j]);
        }
        std::uint8_t* destination = out.data() + std::size_t(y) * row;
        for (std::size_t j = 0; j < row; ++j) destination[j] = to_pixel(accumulator[j]);
    }
    return out;
}

PreparedImage prepare(std::span<const std::uint8_t> bytes, const Limits& limits) {
    if (bytes.empty() || bytes.size() > std::size_t(1) << 30) throw Error("image data is empty or too large");
    const int length = static_cast<int>(bytes.size());
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(bytes.data(), length, &width, &height, &channels)) {
        throw Error("image is not a supported PNG, JPEG, GIF or BMP file");
    }
    if (width < 1 || height < 1) throw Error("image has no pixels");
    if (width > limits.max_side || height > limits.max_side ||
        std::int64_t(width) * height > limits.max_source_pixels) {
        throw Error("image of " + std::to_string(width) + "x" + std::to_string(height) +
                    " pixels is too large");
    }
    const std::unique_ptr<stbi_uc, void (*)(void*)> pixels(
        stbi_load_from_memory(bytes.data(), length, &width, &height, &channels, 0),
        +[](void* p) { stbi_image_free(p); });
    if (!pixels) {
        const char* reason = stbi_failure_reason();
        throw Error(std::string("image could not be decoded") +
                    (reason ? std::string(": ") + reason : std::string()));
    }
    if (channels < 1 || channels > 4) throw Error("image has an unsupported number of channels");

    // To RGB; alpha composited onto white.
    const std::size_t count = std::size_t(width) * std::size_t(height);
    std::vector<std::uint8_t> rgb(count * 3);
    const stbi_uc* src = pixels.get();
    for (std::size_t i = 0; i < count; ++i, src += channels) {
        std::uint8_t r, g, b;
        if (channels >= 3) { r = src[0]; g = src[1]; b = src[2]; }
        else { r = g = b = src[0]; }
        if (channels == 2 || channels == 4) {
            const unsigned a = src[channels - 1];
            const auto over  = [a](unsigned v) {
                return static_cast<std::uint8_t>((v * a + 255U * (255U - a) + 127U) / 255U);
            };
            r = over(r); g = over(g); b = over(b);
        }
        rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
    }

    PreparedImage out;
    out.source_width  = width;
    out.source_height = height;
    const auto [h, w] = smart_resize(height, width, limits.max_tokens);
    out.height        = h;
    out.width         = w;
    out.rgb           = resize_bicubic(rgb, height, width, h, w);
    std::uint64_t hash = 0xCBF29CE484222325ull;
    const std::int32_t dims[2] = {h, w};
    hash     = fnv1a(hash, dims, sizeof(dims));
    out.hash = fnv1a(hash, out.rgb.data(), out.rgb.size());
    return out;
}

} // namespace qwengine::image
