#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace koi::detail {

// Self-contained FIPS 180-4 SHA-256 streaming hasher used for NNUE payload
// integrity verification without external cryptographic dependencies.
class Sha256 final {
public:
    constexpr Sha256() noexcept
        : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

    constexpr void update(std::span<const std::uint8_t> bytes) noexcept {
        std::size_t offset = 0;
        if (buffer_size_ > 0) {
            const std::size_t take = std::min(bytes.size(), 64U - buffer_size_);
            if (take > 0) {
                std::copy_n(bytes.data(), take, buffer_.data() + buffer_size_);
                buffer_size_ += take;
                offset += take;
            }
            if (buffer_size_ == 64U) {
                transform(buffer_.data());
                bit_count_ += 512;
                buffer_size_ = 0;
            }
        }
        while (bytes.size() - offset >= 64U) {
            transform(bytes.data() + offset);
            bit_count_ += 512;
            offset += 64U;
        }
        const std::size_t remaining = bytes.size() - offset;
        if (remaining > 0) {
            std::copy_n(bytes.data() + offset, remaining, buffer_.data());
            buffer_size_ = remaining;
        }
    }

    [[nodiscard]] constexpr std::array<std::uint8_t, 32> finish() noexcept {
        const std::uint64_t original_bits = bit_count_ + buffer_size_ * 8U;
        buffer_[buffer_size_++] = 0x80U;
        if (buffer_size_ > 56U) {
            while (buffer_size_ < 64U) {
                buffer_[buffer_size_++] = 0;
            }
            transform(buffer_.data());
            buffer_size_ = 0;
        }
        while (buffer_size_ < 56U) {
            buffer_[buffer_size_++] = 0;
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            buffer_[buffer_size_++] = static_cast<std::uint8_t>(original_bits >> shift);
        }
        transform(buffer_.data());

        std::array<std::uint8_t, 32> digest{};
        for (std::size_t index = 0; index < 8U; ++index) {
            digest[index * 4] = static_cast<std::uint8_t>(state_[index] >> 24);
            digest[index * 4 + 1] = static_cast<std::uint8_t>(state_[index] >> 16);
            digest[index * 4 + 2] = static_cast<std::uint8_t>(state_[index] >> 8);
            digest[index * 4 + 3] = static_cast<std::uint8_t>(state_[index]);
        }
        return digest;
    }

private:
    constexpr void transform(const std::uint8_t* block) noexcept {
        static constexpr std::array<std::uint32_t, 64> kRoundConstants{
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
            0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
            0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
            0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
            0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
            0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };
        std::array<std::uint32_t, 64> schedule{};
        for (std::size_t index = 0; index < 16U; ++index) {
            const std::size_t offset = index * 4U;
            schedule[index] = (static_cast<std::uint32_t>(block[offset]) << 24) |
                (static_cast<std::uint32_t>(block[offset + 1]) << 16) |
                (static_cast<std::uint32_t>(block[offset + 2]) << 8) |
                static_cast<std::uint32_t>(block[offset + 3]);
        }
        for (std::size_t index = 16U; index < 64U; ++index) {
            const std::uint32_t first = schedule[index - 15];
            const std::uint32_t second = schedule[index - 2];
            const std::uint32_t sigma0 =
                std::rotr(first, 7) ^ std::rotr(first, 18) ^ (first >> 3);
            const std::uint32_t sigma1 =
                std::rotr(second, 17) ^ std::rotr(second, 19) ^ (second >> 10);
            schedule[index] = schedule[index - 16] + sigma0 + schedule[index - 7] + sigma1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t index = 0; index < 64U; ++index) {
            const std::uint32_t sigma1 =
                std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t choose = (e & f) ^ (~e & g);
            const std::uint32_t temporary1 =
                h + sigma1 + choose + kRoundConstants[index] + schedule[index];
            const std::uint32_t sigma0 =
                std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary2 = sigma0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary1 + temporary2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffer_size_ = 0;
    std::uint64_t bit_count_ = 0;
};

[[nodiscard]] constexpr std::array<std::uint8_t, 32> sha256(
    std::span<const std::uint8_t> bytes) noexcept {
    Sha256 hasher;
    hasher.update(bytes);
    return hasher.finish();
}

static_assert(
    sha256({}) == std::array<std::uint8_t, 32>{
        0xe3U, 0xb0U, 0xc4U, 0x42U, 0x98U, 0xfcU, 0x1cU, 0x14U,
        0x9aU, 0xfbU, 0xf4U, 0xc8U, 0x99U, 0x6fU, 0xb9U, 0x24U,
        0x27U, 0xaeU, 0x41U, 0xe4U, 0x64U, 0x9bU, 0x93U, 0x4cU,
        0xa4U, 0x95U, 0x99U, 0x1bU, 0x78U, 0x52U, 0xb8U, 0x55U},
    "FIPS 180-4 empty SHA-256 vector must verify at compile time");

static_assert([]() constexpr -> bool {
    constexpr std::array<std::uint8_t, 3> kAbc{'a', 'b', 'c'};
    constexpr std::array<std::uint8_t, 32> kAbcDigest{
        0xbaU, 0x78U, 0x16U, 0xbfU, 0x8fU, 0x01U, 0xcfU, 0xeaU,
        0x41U, 0x41U, 0x40U, 0xdeU, 0x5dU, 0xaeU, 0x22U, 0x23U,
        0xb0U, 0x03U, 0x61U, 0xa3U, 0x96U, 0x17U, 0x7aU, 0x9cU,
        0xb4U, 0x10U, 0xffU, 0x61U, 0xf2U, 0x00U, 0x15U, 0xadU};
    if (sha256(kAbc) != kAbcDigest) {
        return false;
    }
    Sha256 streamed;
    std::array<std::uint8_t, 100> block{};
    block.fill(static_cast<std::uint8_t>('A'));
    streamed.update(std::span<const std::uint8_t>{block}.first(37));
    streamed.update(std::span<const std::uint8_t>{block}.subspan(37));
    constexpr std::array<std::uint8_t, 32> kHundredADigest{
        0xd8U, 0x2cU, 0x6aU, 0xa1U, 0x33U, 0xa0U, 0xfcU, 0x25U,
        0xb0U, 0x87U, 0xf4U, 0x6aU, 0xd7U, 0xedU, 0x2aU, 0x30U,
        0x42U, 0x77U, 0x2eU, 0x61U, 0x2eU, 0x01U, 0x55U, 0x71U,
        0xe6U, 0x17U, 0x53U, 0xffU, 0x55U, 0xbaU, 0x6dU, 0xa8U};
    return streamed.finish() == kHundredADigest && sha256(block) == kHundredADigest;
}(), "FIPS 180-4 single-block and multi-block streaming SHA-256 vectors must verify at compile time");

[[nodiscard]] inline std::string sha256_hex(std::span<const std::uint8_t> bytes) {
    static constexpr std::string_view kHex = "0123456789abcdef";
    const std::array<std::uint8_t, 32> digest = sha256(bytes);
    std::string hex;
    hex.reserve(64);
    for (const std::uint8_t byte : digest) {
        hex.push_back(kHex[byte >> 4U]);
        hex.push_back(kHex[byte & 0x0FU]);
    }
    return hex;
}

} // namespace koi::detail
