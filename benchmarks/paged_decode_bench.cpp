#include "../include/kv_layout.hpp"
#include "../include/kv_slab_pool.hpp"
#include "../include/paged_attention_neon.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace conveyor_kv;
using Clock = std::chrono::steady_clock;

int main() {
    std::cout << "====================================================================\n";
    std::cout << " CONVEYOR-KV: Pure C++20 NEON GQA PagedAttention Decode (Zero Python)\n";
    std::cout << " Geometry: 32 Q heads / 8 KV heads (4:1 GQA), head_dim=128, FP16 KV\n";
    std::cout << "====================================================================\n\n";

    constexpr size_t kMaxPages = 1024; // 16,384 tokens = 64 MiB KV-cache per layer
    SharedKVSlabArena arena(kMaxPages);
    arena.prefault();

    // Populate synthetic FP16 K/V slabs deterministically
    for (size_t p = 0; p < kMaxPages; ++p) {
        __fp16* page_fp16 = reinterpret_cast<__fp16*>(arena.page_ptr(static_cast<uint32_t>(p)));
        constexpr size_t kTotalFp16 = kKVPageBytes / sizeof(__fp16);
        uint64_t s = splitmix64(0x123456789abcdef0ULL ^ p);
        for (size_t i = 0; i < kTotalFp16; ++i) {
            s = splitmix64(s + i);
            float val = (static_cast<float>(s & 0xFFFF) / 65535.0f - 0.5f) * 0.5f;
            page_fp16[i] = static_cast<__fp16>(val);
        }
    }

    std::vector<float> q(kNumQHeads * kHeadDim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = (static_cast<float>((i * 37) % 100) / 100.0f - 0.5f);
    }

    std::vector<uint32_t> page_table(kMaxPages);
    for (size_t i = 0; i < kMaxPages; ++i) {
        page_table[i] = static_cast<uint32_t>(i);
    }

    // 1. Exact numerical verification: GQA-4 4T NEON vs Scalar Reference (512 tokens = 32 pages)
    std::vector<float> out_neon(kNumQHeads * kHeadDim, 0.0f);
    std::vector<float> out_gqa4(kNumQHeads * kHeadDim, 0.0f);
    std::vector<float> out_ref(kNumQHeads * kHeadDim, 0.0f);

    paged_attention_decode_gqa4_4t(arena, page_table.data(), 32, q.data(), out_gqa4.data());
    paged_attention_decode_scalar(arena, page_table.data(), 32, q.data(), out_ref.data());

    float max_abs_err = 0.0f;
    for (size_t i = 0; i < out_gqa4.size(); ++i) {
        float err = std::fabs(out_gqa4[i] - out_ref[i]);
        if (err > max_abs_err) max_abs_err = err;
    }

    std::cout << "[Numerical Verification] GQA-4 4T NEON vs FP32-accum Scalar (512 tokens): "
              << "max_abs_err = " << std::scientific << std::setprecision(2) << max_abs_err
              << (max_abs_err < 1e-4f ? " -> PASS\n\n" : " -> FAIL\n\n");
    if (max_abs_err >= 1e-4f) return 1;

    // 2. Context-length sweep: Scalar -> 1T NEON -> 1T GQA-4 -> 4T GQA-4
    std::cout << std::fixed;
    std::cout << "| Context | KV Size | Scalar | 1T NEON | 1T GQA-4 | 4T GQA-4 | Speedup (vs Scalar) | Eff. KV BW |\n";
    std::cout << "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";

    const size_t page_counts[] = {32, 128, 512, 1024}; // 512, 2048, 8192, 16384 tokens
    for (size_t np : page_counts) {
        const size_t iters = (np <= 128) ? 100 : 20;
        const size_t tokens = np * kTokensPerPage;
        const double kv_mb = (static_cast<double>(np) * static_cast<double>(kKVPageBytes)) / (1024.0 * 1024.0);

        // Warmup
        paged_attention_decode_gqa4_4t(arena, page_table.data(), np, q.data(), out_gqa4.data());

        // 4T GQA-4
        auto t0 = Clock::now();
        for (size_t it = 0; it < iters; ++it)
            paged_attention_decode_gqa4_4t(arena, page_table.data(), np, q.data(), out_gqa4.data());
        double gqa4_4t_us = (std::chrono::duration<double>(Clock::now() - t0).count() * 1e6) / static_cast<double>(iters);

        // 1T GQA-4
        t0 = Clock::now();
        for (size_t it = 0; it < iters; ++it)
            paged_attention_decode_gqa4_1t(arena, page_table.data(), np, q.data(), out_gqa4.data());
        double gqa4_1t_us = (std::chrono::duration<double>(Clock::now() - t0).count() * 1e6) / static_cast<double>(iters);

        // 1T NEON (unfused)
        const size_t neon_iters = (np <= 128) ? 40 : 10;
        t0 = Clock::now();
        for (size_t it = 0; it < neon_iters; ++it)
            paged_attention_decode_neon(arena, page_table.data(), np, q.data(), out_neon.data());
        double neon_1t_us = (std::chrono::duration<double>(Clock::now() - t0).count() * 1e6) / static_cast<double>(neon_iters);

        // Scalar
        const size_t scalar_iters = (np <= 128) ? 20 : 5;
        t0 = Clock::now();
        for (size_t it = 0; it < scalar_iters; ++it)
            paged_attention_decode_scalar(arena, page_table.data(), np, q.data(), out_ref.data());
        double scalar_us = (std::chrono::duration<double>(Clock::now() - t0).count() * 1e6) / static_cast<double>(scalar_iters);

        double eff_gb_s = (static_cast<double>(np) * static_cast<double>(kKVPageBytes)) / (gqa4_4t_us * 1e3);

        std::cout << "| " << std::setw(6) << tokens
                  << " | " << std::setw(5) << std::setprecision(1) << kv_mb << " MiB"
                  << " | " << std::setw(7) << std::setprecision(1) << scalar_us << " us"
                  << " | " << std::setw(7) << std::setprecision(1) << neon_1t_us << " us"
                  << " | " << std::setw(7) << std::setprecision(1) << gqa4_1t_us << " us"
                  << " | " << std::setw(7) << std::setprecision(1) << gqa4_4t_us << " us"
                  << " | " << std::setw(6) << std::setprecision(2) << (scalar_us / gqa4_4t_us) << "x"
                  << " | " << std::setw(6) << std::setprecision(2) << eff_gb_s << " GB/s |\n";
    }

    return 0;
}
