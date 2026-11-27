#pragma once
#include "kv_layout.hpp"
#include "kv_slab_pool.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define CONVEYOR_KV_HAS_NEON 1
#else
#define CONVEYOR_KV_HAS_NEON 0
#endif

namespace conveyor_kv {

// ============================================================================
// BARE-METAL C++20 GQA PAGED-ATTENTION DECODE KERNEL (Zero Python / Zero Copy)
//
// Reads K/V FP16 directly in-place from SharedKVSlabArena 64 KiB pages:
//   Page layout (65,536 bytes):
//     K-slab: [kTokensPerPage=16][kNumKVHeads=8][kHeadDim=128] of __fp16 (32 KiB)
//     V-slab: [kTokensPerPage=16][kNumKVHeads=8][kHeadDim=128] of __fp16 (32 KiB)
//
// Uses online softmax (FlashDecoding 1-pass streaming) so we never materialize
// an O(seq_len) attention score buffer.
// ============================================================================

inline constexpr uint32_t kNumQHeads = 32; // Llama-3-8B: 32 Q heads, 8 KV heads (4:1 GQA)
inline constexpr uint32_t kGqaGroupSize = kNumQHeads / kNumKVHeads;
inline constexpr size_t kHalfPageElements = static_cast<size_t>(kTokensPerPage) * kNumKVHeads * kHeadDim;

// Helper: dot product of FP32 query[128] and FP16 key[128]
inline float dot_f32_f16_neon(const float* __restrict__ q, const __fp16* __restrict__ k) noexcept {
#if CONVEYOR_KV_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (uint32_t d = 0; d < kHeadDim; d += 16) {
        float16x8_t k_lo = vld1q_f16(k + d);
        float16x8_t k_hi = vld1q_f16(k + d + 8);

        float32x4_t k0 = vcvt_f32_f16(vget_low_f16(k_lo));
        float32x4_t k1 = vcvt_f32_f16(vget_high_f16(k_lo));
        float32x4_t k2 = vcvt_f32_f16(vget_low_f16(k_hi));
        float32x4_t k3 = vcvt_f32_f16(vget_high_f16(k_hi));

        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d), k0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), k1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(q + d + 8), k2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(q + d + 12), k3);
    }

    float32x4_t sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    return vaddvq_f32(sum);
#else
    float s = 0.0f;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
        s += q[d] * static_cast<float>(k[d]);
    }
    return s;
#endif
}

// Helper: out[128] = out[128] * scale_old + weight * FP32(v[128])
inline void axpby_f32_f16_neon(float* __restrict__ out, float scale_old,
                               float weight, const __fp16* __restrict__ v) noexcept {
#if CONVEYOR_KV_HAS_NEON
    float32x4_t v_scale = vdupq_n_f32(scale_old);
    float32x4_t v_w = vdupq_n_f32(weight);

    for (uint32_t d = 0; d < kHeadDim; d += 8) {
        float16x8_t vh = vld1q_f16(v + d);
        float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh));
        float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh));

        float32x4_t o0 = vld1q_f32(out + d);
        float32x4_t o1 = vld1q_f32(out + d + 4);

        o0 = vfmaq_f32(vmulq_f32(o0, v_scale), v0, v_w);
        o1 = vfmaq_f32(vmulq_f32(o1, v_scale), v1, v_w);

        vst1q_f32(out + d, o0);
        vst1q_f32(out + d + 4, o1);
    }
#else
    for (uint32_t d = 0; d < kHeadDim; ++d) {
        out[d] = out[d] * scale_old + weight * static_cast<float>(v[d]);
    }
#endif
}

// NEON-accelerated GQA PagedAttention Decode (single token, all 32 Q heads)
inline void paged_attention_decode_neon(
    const SharedKVSlabArena& arena,
    const uint32_t* page_table,
    size_t num_pages,
    const float* __restrict__ q_all_heads, // [kNumQHeads * kHeadDim]
    float* __restrict__ out_all_heads      // [kNumQHeads * kHeadDim]
) noexcept {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    for (uint32_t qh = 0; qh < kNumQHeads; ++qh) {
        const uint32_t kvh = qh / kGqaGroupSize;
        const float* q = q_all_heads + qh * kHeadDim;
        float* out = out_all_heads + qh * kHeadDim;

        for (uint32_t d = 0; d < kHeadDim; ++d) out[d] = 0.0f;

        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        for (size_t p = 0; p < num_pages; ++p) {
            const __fp16* page_base = reinterpret_cast<const __fp16*>(arena.page_ptr(page_table[p]));
            const __fp16* k_slab = page_base;
            const __fp16* v_slab = page_base + kHalfPageElements;

            for (uint32_t t = 0; t < kTokensPerPage; ++t) {
                const size_t offset = (static_cast<size_t>(t) * kNumKVHeads + kvh) * kHeadDim;
                const float score = dot_f32_f16_neon(q, k_slab + offset) * inv_sqrt_d;

                const float m_new = (score > m_i) ? score : m_i;
                const float alpha = std::exp(m_i - m_new);
                const float beta = std::exp(score - m_new);

                axpby_f32_f16_neon(out, alpha, beta, v_slab + offset);
                l_i = l_i * alpha + beta;
                m_i = m_new;
            }
        }

        const float inv_l = 1.0f / l_i;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            out[d] *= inv_l;
        }
    }
}

// ============================================================================
// GQA-4 GROUP-FUSED NEON KERNEL (Loads each K/V vector ONCE for all 4 Q heads)
// Cuts KV memory traffic & FP16->FP32 conversions by 4x.
// ============================================================================
inline void paged_attention_decode_kvh_group_neon(
    const SharedKVSlabArena& arena,
    const uint32_t* page_table,
    size_t num_pages,
    uint32_t kvh,
    const float* __restrict__ q_all_heads,
    float* __restrict__ out_all_heads
) noexcept {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const uint32_t q_base = kvh * kGqaGroupSize;

    const float* q0 = q_all_heads + (q_base + 0) * kHeadDim;
    const float* q1 = q_all_heads + (q_base + 1) * kHeadDim;
    const float* q2 = q_all_heads + (q_base + 2) * kHeadDim;
    const float* q3 = q_all_heads + (q_base + 3) * kHeadDim;

    float* o0 = out_all_heads + (q_base + 0) * kHeadDim;
    float* o1 = out_all_heads + (q_base + 1) * kHeadDim;
    float* o2 = out_all_heads + (q_base + 2) * kHeadDim;
    float* o3 = out_all_heads + (q_base + 3) * kHeadDim;

    for (uint32_t d = 0; d < kHeadDim; ++d) {
        o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f;
    }

    float m[4] = {
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()
    };
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (size_t p = 0; p < num_pages; ++p) {
        const __fp16* page_base = reinterpret_cast<const __fp16*>(arena.page_ptr(page_table[p]));
        const __fp16* k_slab = page_base;
        const __fp16* v_slab = page_base + kHalfPageElements;

        for (uint32_t t = 0; t < kTokensPerPage; ++t) {
            const size_t offset = (static_cast<size_t>(t) * kNumKVHeads + kvh) * kHeadDim;
            const __fp16* k_ptr = k_slab + offset;
            const __fp16* v_ptr = v_slab + offset;

            // 1. Load K ONCE, dot against all 4 Q heads in parallel
#if CONVEYOR_KV_HAS_NEON
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);

            for (uint32_t d = 0; d < kHeadDim; d += 8) {
                float16x8_t kh = vld1q_f16(k_ptr + d);
                float32x4_t k_lo = vcvt_f32_f16(vget_low_f16(kh));
                float32x4_t k_hi = vcvt_f32_f16(vget_high_f16(kh));

                a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), k_lo);
                a0 = vfmaq_f32(a0, vld1q_f32(q0 + d + 4), k_hi);

                a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), k_lo);
                a1 = vfmaq_f32(a1, vld1q_f32(q1 + d + 4), k_hi);

                a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), k_lo);
                a2 = vfmaq_f32(a2, vld1q_f32(q2 + d + 4), k_hi);

                a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), k_lo);
                a3 = vfmaq_f32(a3, vld1q_f32(q3 + d + 4), k_hi);
            }
            float s[4] = {
                vaddvq_f32(a0) * inv_sqrt_d,
                vaddvq_f32(a1) * inv_sqrt_d,
                vaddvq_f32(a2) * inv_sqrt_d,
                vaddvq_f32(a3) * inv_sqrt_d
            };
#else
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t d = 0; d < kHeadDim; ++d) {
                float kv = static_cast<float>(k_ptr[d]);
                s[0] += q0[d] * kv; s[1] += q1[d] * kv;
                s[2] += q2[d] * kv; s[3] += q3[d] * kv;
            }
            for (int g = 0; g < 4; ++g) s[g] *= inv_sqrt_d;
#endif

            float alpha[4], beta[4];
            for (int g = 0; g < 4; ++g) {
                float m_new = (s[g] > m[g]) ? s[g] : m[g];
                alpha[g] = std::exp(m[g] - m_new);
                beta[g]  = std::exp(s[g] - m_new);
                l[g] = l[g] * alpha[g] + beta[g];
                m[g] = m_new;
            }

            // 2. Load V ONCE, update all 4 output heads in parallel
#if CONVEYOR_KV_HAS_NEON
            float32x4_t al0 = vdupq_n_f32(alpha[0]), be0 = vdupq_n_f32(beta[0]);
            float32x4_t al1 = vdupq_n_f32(alpha[1]), be1 = vdupq_n_f32(beta[1]);
            float32x4_t al2 = vdupq_n_f32(alpha[2]), be2 = vdupq_n_f32(beta[2]);
            float32x4_t al3 = vdupq_n_f32(alpha[3]), be3 = vdupq_n_f32(beta[3]);

            for (uint32_t d = 0; d < kHeadDim; d += 8) {
                float16x8_t vh = vld1q_f16(v_ptr + d);
                float32x4_t v_lo = vcvt_f32_f16(vget_low_f16(vh));
                float32x4_t v_hi = vcvt_f32_f16(vget_high_f16(vh));

                vst1q_f32(o0 + d,     vfmaq_f32(vmulq_f32(vld1q_f32(o0 + d),     al0), v_lo, be0));
                vst1q_f32(o0 + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(o0 + d + 4), al0), v_hi, be0));

                vst1q_f32(o1 + d,     vfmaq_f32(vmulq_f32(vld1q_f32(o1 + d),     al1), v_lo, be1));
                vst1q_f32(o1 + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(o1 + d + 4), al1), v_hi, be1));

                vst1q_f32(o2 + d,     vfmaq_f32(vmulq_f32(vld1q_f32(o2 + d),     al2), v_lo, be2));
                vst1q_f32(o2 + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(o2 + d + 4), al2), v_hi, be2));

                vst1q_f32(o3 + d,     vfmaq_f32(vmulq_f32(vld1q_f32(o3 + d),     al3), v_lo, be3));
                vst1q_f32(o3 + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(o3 + d + 4), al3), v_hi, be3));
            }
#else
            for (uint32_t d = 0; d < kHeadDim; ++d) {
                float vv = static_cast<float>(v_ptr[d]);
                o0[d] = o0[d] * alpha[0] + beta[0] * vv;
                o1[d] = o1[d] * alpha[1] + beta[1] * vv;
                o2[d] = o2[d] * alpha[2] + beta[2] * vv;
                o3[d] = o3[d] * alpha[3] + beta[3] * vv;
            }
#endif
        }
    }

    float* outs[4] = {o0, o1, o2, o3};
    for (int g = 0; g < 4; ++g) {
        float inv_l = 1.0f / l[g];
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            outs[g][d] *= inv_l;
        }
    }
}

// Single-threaded GQA-4 fused
inline void paged_attention_decode_gqa4_1t(
    const SharedKVSlabArena& arena,
    const uint32_t* page_table,
    size_t num_pages,
    const float* __restrict__ q_all_heads,
    float* __restrict__ out_all_heads
) noexcept {
    for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
        paged_attention_decode_kvh_group_neon(arena, page_table, num_pages, kvh, q_all_heads, out_all_heads);
    }
}

// 4-Core Parallel GQA-4 fused (2 KV heads per thread on Apple M2's 4 P-cores)
inline void paged_attention_decode_gqa4_4t(
    const SharedKVSlabArena& arena,
    const uint32_t* page_table,
    size_t num_pages,
    const float* __restrict__ q_all_heads,
    float* __restrict__ out_all_heads
) {
    std::thread workers[4];
    for (uint32_t tid = 0; tid < 4; ++tid) {
        workers[tid] = std::thread([&, tid]() {
            paged_attention_decode_kvh_group_neon(arena, page_table, num_pages, tid * 2,     q_all_heads, out_all_heads);
            paged_attention_decode_kvh_group_neon(arena, page_table, num_pages, tid * 2 + 1, q_all_heads, out_all_heads);
        });
    }
    for (auto& w : workers) w.join();
}

// Scalar reference implementation for exact numerical verification
inline void paged_attention_decode_scalar(
    const SharedKVSlabArena& arena,
    const uint32_t* page_table,
    size_t num_pages,
    const float* __restrict__ q_all_heads,
    float* __restrict__ out_all_heads
) noexcept {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    for (uint32_t qh = 0; qh < kNumQHeads; ++qh) {
        const uint32_t kvh = qh / kGqaGroupSize;
        const float* q = q_all_heads + qh * kHeadDim;
        float* out = out_all_heads + qh * kHeadDim;

        for (uint32_t d = 0; d < kHeadDim; ++d) out[d] = 0.0f;

        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        for (size_t p = 0; p < num_pages; ++p) {
            const __fp16* page_base = reinterpret_cast<const __fp16*>(arena.page_ptr(page_table[p]));
            const __fp16* k_slab = page_base;
            const __fp16* v_slab = page_base + kHalfPageElements;

            for (uint32_t t = 0; t < kTokensPerPage; ++t) {
                const size_t offset = (static_cast<size_t>(t) * kNumKVHeads + kvh) * kHeadDim;
                float score = 0.0f;
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    score += q[d] * static_cast<float>(k_slab[offset + d]);
                }
                score *= inv_sqrt_d;

                const float m_new = (score > m_i) ? score : m_i;
                const float alpha = std::exp(m_i - m_new);
                const float beta = std::exp(score - m_new);

                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    out[d] = out[d] * alpha + beta * static_cast<float>(v_slab[offset + d]);
                }
                l_i = l_i * alpha + beta;
                m_i = m_new;
            }
        }

        const float inv_l = 1.0f / l_i;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            out[d] *= inv_l;
        }
    }
}

} // namespace conveyor_kv
