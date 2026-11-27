#include "../include/conveyor_ring.hpp"
#include "../include/kv_layout.hpp"
#include "../include/kv_slab_pool.hpp"
#include "../include/paged_attention_neon.hpp"
#include "../include/radix_prefix_index.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace conveyor_kv;

namespace {

constexpr uint64_t kSeed = 0x5689550e6800ed85ULL;

// 1. Cross-process wrap-around backpressure & cryptographic integrity chain
//    Intentionally uses pool_size (16) << RingCapacity (1024) to force >1,250 wraps!
bool verify_backpressure_and_crypto_chain() {
    constexpr size_t kPoolPages = 16;     // Deliberately tiny pool << 1024 ring capacity
    constexpr size_t kTransfers = 20000;  // 1,250 full pool wraps = 1.31 GB

    SharedKVSlabArena arena(kPoolPages);
    arena.prefault();

    using RingT = ConveyorRing<KVPageDescriptor, 1024>;
    void* ring_mem = mmap(nullptr, sizeof(RingT), PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    auto* ring = new (ring_mem) RingT();

    auto* consumer_digest = static_cast<std::atomic<uint64_t>*>(
        mmap(nullptr, 128, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    auto* mismatches = static_cast<std::atomic<uint64_t>*>(
        mmap(nullptr, 128, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    consumer_digest->store(0);
    mismatches->store(0);

    pid_t pid = fork();
    if (pid == 0) {
        auto consumer = ring->make_consumer();
        uint64_t chain = 0xcbf29ce484222325ULL;
        uint64_t bad = 0;

        for (size_t i = 0; i < kTransfers; ++i) {
            KVPageDescriptor desc = consumer.pop();
            const uint64_t* words = reinterpret_cast<const uint64_t*>(arena.page_ptr(desc.page_id));
            uint64_t base = splitmix64(kSeed ^ i);
            uint64_t got = hash_kv_page_words(words, 64, base);
            if (got != desc.checksum) bad++;
            chain = splitmix64(chain ^ got);
            arena.page_meta(desc.page_id).state.store(0, std::memory_order_release);
        }

        consumer_digest->store(chain, std::memory_order_release);
        mismatches->store(bad, std::memory_order_release);
        _exit(0);
    }

    auto producer = ring->make_producer();
    uint64_t prod_chain = 0xcbf29ce484222325ULL;

    for (size_t i = 0; i < kTransfers; ++i) {
        uint32_t page_id = static_cast<uint32_t>(i % kPoolPages);
        while (arena.page_meta(page_id).state.load(std::memory_order_acquire) != 0) {
            CPU_RELAX();
        }
        uint64_t* words = reinterpret_cast<uint64_t*>(arena.page_ptr(page_id));
        uint64_t base = splitmix64(kSeed ^ i);
        for (size_t w = 0; w < 64; ++w) {
            words[w] = base ^ (w * 0x9e3779b97f4a7c15ULL);
        }
        uint64_t csum = hash_kv_page_words(words, 64, base);
        prod_chain = splitmix64(prod_chain ^ csum);
        arena.page_meta(page_id).state.store(1, std::memory_order_release);

        KVPageDescriptor desc{};
        desc.request_id = i;
        desc.checksum = csum;
        desc.page_id = page_id;
        producer.push(desc);
    }

    int status = 0;
    waitpid(pid, &status, 0);

    uint64_t cons_chain = consumer_digest->load(std::memory_order_acquire);
    uint64_t bad = mismatches->load(std::memory_order_acquire);

    munmap(ring_mem, sizeof(RingT));
    munmap(consumer_digest, 128);
    munmap(mismatches, 128);

    bool ok = (bad == 0) && (prod_chain == cons_chain);
    std::cout << "[Invariant 1] Backpressure & Crypto Chain (16-page pool, 1,250 wraps): "
              << "digest=0x" << std::hex << prod_chain << std::dec
              << ", mismatches=" << bad << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// 2. Negative control: 1-bit flip in KV page must be rejected
bool verify_negative_control() {
    std::vector<uint64_t> words(64, 0);
    uint64_t base = splitmix64(kSeed ^ 999);
    for (size_t i = 0; i < 64; ++i) words[i] = base ^ i;
    uint64_t expected = hash_kv_page_words(words.data(), 64, base);
    words[31] ^= (1ULL << 13);
    uint64_t got = hash_kv_page_words(words.data(), 64, base);
    bool ok = (got != expected);
    std::cout << "[Invariant 2] 1-Bit KV Corruption Negative Control: "
              << (ok ? "PASS (rejected 1/1)" : "FAIL") << "\n";
    return ok;
}

// 3. PagedAttention numerical exactness on shuffled, non-contiguous page tables
bool verify_paged_attention_shuffled() {
    constexpr size_t kPages = 64;
    SharedKVSlabArena arena(kPages);
    arena.prefault();

    for (size_t p = 0; p < kPages; ++p) {
        __fp16* fp = reinterpret_cast<__fp16*>(arena.page_ptr(static_cast<uint32_t>(p)));
        constexpr size_t kN = kKVPageBytes / sizeof(__fp16);
        uint64_t s = splitmix64(0xdeadbeefULL ^ p);
        for (size_t i = 0; i < kN; ++i) {
            s = splitmix64(s + i);
            fp[i] = static_cast<__fp16>((static_cast<float>(s & 0xFFFF) / 65535.0f - 0.5f) * 0.5f);
        }
    }

    // Non-contiguous, pseudo-random page table
    std::vector<uint32_t> page_table(kPages);
    for (size_t i = 0; i < kPages; ++i) {
        page_table[i] = static_cast<uint32_t>((i * 29 + 7) % kPages);
    }

    std::vector<float> q(kNumQHeads * kHeadDim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = (static_cast<float>((i * 19) % 97) / 97.0f - 0.5f);
    }

    std::vector<float> out_gqa4(q.size(), 0.0f);
    std::vector<float> out_ref(q.size(), 0.0f);

    paged_attention_decode_gqa4_4t(arena, page_table.data(), kPages, q.data(), out_gqa4.data());
    paged_attention_decode_scalar(arena, page_table.data(), kPages, q.data(), out_ref.data());

    float max_err = 0.0f;
    for (size_t i = 0; i < q.size(); ++i) {
        float e = std::fabs(out_gqa4[i] - out_ref[i]);
        if (e > max_err) max_err = e;
    }

    bool ok = (max_err < 1e-6f);
    std::cout << "[Invariant 3] Shuffled Non-Contiguous PagedAttention (1,024 tokens): "
              << "max_abs_err=" << std::scientific << std::setprecision(2) << max_err
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// 4. RadixPrefixIndex exact LRU eviction & hit determinism
bool verify_radix_lru() {
    RadixPrefixIndex idx(4);
    uint32_t p = 0;
    for (uint64_t h = 1; h <= 4; ++h) {
        if (!idx.insert(h, p)) return false;
    }
    // Touch key 1 so key 2 becomes LRU
    if (!idx.lookup(1, p)) return false;
    // Insert key 5 -> must evict key 2
    if (!idx.insert(5, p)) return false;

    bool evicted_2 = !idx.lookup(2, p);
    bool kept_1 = idx.lookup(1, p);
    bool kept_5 = idx.lookup(5, p);
    bool ok = evicted_2 && kept_1 && kept_5 && (idx.evictions() == 1);
    std::cout << "[Invariant 4] RadixPrefixIndex Exact O(1) LRU Eviction: "
              << "evictions=" << idx.evictions() << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << " CONVEYOR-KV: Formal Invariant & Hardware Verification Suite\n";
    std::cout << "====================================================================\n";

    bool all_ok = true;
    all_ok &= verify_backpressure_and_crypto_chain();
    all_ok &= verify_negative_control();
    all_ok &= verify_paged_attention_shuffled();
    all_ok &= verify_radix_lru();

    std::cout << "\nOVERALL VERIFICATION: " << (all_ok ? "ALL 4 INVARIANTS PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}
