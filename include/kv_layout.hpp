#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace conveyor_kv {

// ============================================================================
// REALISTIC LLM KV-CACHE PAGE GEOMETRY (Llama-3-8B / GQA-8 FP16)
//   - 16 tokens per page (PagedAttention standard block size)
//   - 8 KV heads (Grouped-Query Attention)
//   - 128 head_dim
//   - 2 tensors (K + V) * 2 bytes (FP16)
//   => 16 * 8 * 128 * 2 * 2 = 65,536 bytes (64 KiB) per layer-page
// ============================================================================
inline constexpr uint32_t kTokensPerPage = 16;
inline constexpr uint32_t kNumKVHeads = 8;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr size_t kKVPageBytes =
    static_cast<size_t>(kTokensPerPage) * kNumKVHeads * kHeadDim * 2 * sizeof(uint16_t);
static_assert(kKVPageBytes == 65536, "Expected 64 KiB KV page size");

// Descriptor flags
inline constexpr uint32_t kFlagNone        = 0;
inline constexpr uint32_t kFlagEndOfPrefill = 1u << 0;
inline constexpr uint32_t kFlagPrefixHit   = 1u << 1;
inline constexpr uint32_t kFlagShutdown    = 1u << 31;

// ============================================================================
// ZERO-COPY KV PAGE DESCRIPTOR (48 bytes)
// Fuses with 8-byte atomic sequence inside a SINGLE 128-byte Apple Silicon
// cache line in ConveyorRing<KVPageDescriptor>.
// ============================================================================
struct KVPageDescriptor {
    uint64_t request_id{0};
    uint64_t block_hash{0};      // Rolling prefix hash for RadixPrefixIndex
    uint64_t checksum{0};        // Exact-delivery integrity check (FNV-1a / SplitMix64)
    uint32_t page_id{0};         // Index into shared KVSlabPool
    uint32_t layer_idx{0};       // Transformer layer index
    uint32_t token_offset{0};    // Starting token position in sequence
    uint32_t num_tokens{0};      // Valid tokens in this page (1..kTokensPerPage)
    uint32_t flags{kFlagNone};
    uint32_t reserved{0};
};

static_assert(std::is_trivially_copyable_v<KVPageDescriptor>, "Descriptor must be trivially copyable");
static_assert(sizeof(KVPageDescriptor) == 48, "Descriptor must fit cleanly inside 128B cache-line slot");

// Fast 64-bit SplitMix64 mixer for rolling prefix hashing & integrity verification
inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_kv_page_words(const uint64_t* words, size_t num_words, uint64_t seed) noexcept {
    uint64_t h = seed ^ 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < num_words; ++i) {
        h ^= words[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

} // namespace conveyor_kv
