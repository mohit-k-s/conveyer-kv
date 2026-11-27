#include "../include/conveyor_ring.hpp"
#include "../include/kv_layout.hpp"
#include "../include/kv_slab_pool.hpp"
#include "../include/paged_attention_neon.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <zmq.h>

using namespace conveyor_kv;
using Clock = std::chrono::steady_clock;

namespace {

// End-to-End TTFT Verification:
//   Measures wall-clock time from [Prefill Complete] -> [All 32 Layers Handed Off] -> [Layer-0 GQA-4 NEON Decode Token #1]
//   Verifies bit-exact attention output (max_abs_err == 0.0) between ZeroMQ copy path and Conveyor-KV zero-copy path.

struct TTFTResult {
    double handoff_ms;
    double decode_ms;
    double total_ttft_ms;
    std::vector<float> out_token;
};

void populate_layer0_fp16(SharedKVSlabArena& arena, size_t pages_per_layer) {
    for (size_t p = 0; p < pages_per_layer; ++p) {
        __fp16* fp = reinterpret_cast<__fp16*>(arena.page_ptr(static_cast<uint32_t>(p)));
        constexpr size_t kN = kKVPageBytes / sizeof(__fp16);
        uint64_t s = splitmix64(0xabcdef0123456789ULL ^ p);
        for (size_t i = 0; i < kN; ++i) {
            s = splitmix64(s + i);
            fp[i] = static_cast<__fp16>((static_cast<float>(s & 0xFFFF) / 65535.0f - 0.5f) * 0.5f);
        }
    }
}

TTFTResult run_conveyor_ttft(SharedKVSlabArena& arena, size_t total_pages, size_t pages_per_layer,
                             const std::vector<float>& q) {
    using RingT = ConveyorRing<KVPageDescriptor, 1024>;
    void* ring_mem = mmap(nullptr, sizeof(RingT), PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    auto* ring = new (ring_mem) RingT();

    // Shared output buffer for Decode PID to write Token #1 + timing
    struct SharedOut {
        double handoff_ms;
        double decode_ms;
        float out[kNumQHeads * kHeadDim];
    };
    auto* shm_out = static_cast<SharedOut*>(
        mmap(nullptr, sizeof(SharedOut), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));

    int ready_pipe[2];
    if (pipe(ready_pipe) != 0) std::abort();

    pid_t pid = fork();
    if (pid == 0) {
        // Decode PID
        close(ready_pipe[0]);
        auto consumer = ring->make_consumer();
        std::vector<uint32_t> layer0_pt(pages_per_layer);

        char go = 1;
        if (write(ready_pipe[1], &go, 1) != 1) _exit(1);
        close(ready_pipe[1]);

        auto t0 = Clock::now();
        for (size_t i = 0; i < total_pages; ++i) {
            KVPageDescriptor desc = consumer.pop();
            if (i < pages_per_layer) {
                layer0_pt[i] = desc.page_id;
            }
        }
        auto t1 = Clock::now();

        // Immediately run real GQA-4 4-core NEON PagedAttention on Layer 0
        paged_attention_decode_gqa4_4t(arena, layer0_pt.data(), pages_per_layer, q.data(), shm_out->out);
        auto t2 = Clock::now();

        shm_out->handoff_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        shm_out->decode_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        _exit(0);
    }

    // Prefill PID
    close(ready_pipe[1]);
    char go = 0;
    if (read(ready_pipe[0], &go, 1) != 1) std::abort();
    close(ready_pipe[0]);

    auto producer = ring->make_producer();
    auto t0 = Clock::now();
    for (size_t i = 0; i < total_pages; ++i) {
        KVPageDescriptor desc{};
        desc.request_id = 1;
        desc.page_id = static_cast<uint32_t>(i);
        desc.layer_idx = static_cast<uint32_t>(i / pages_per_layer);
        desc.num_tokens = kTokensPerPage;
        producer.push(desc);
    }

    int status = 0;
    waitpid(pid, &status, 0);
    auto t1 = Clock::now();

    TTFTResult res{};
    res.handoff_ms = shm_out->handoff_ms;
    res.decode_ms  = shm_out->decode_ms;
    res.total_ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.out_token.assign(shm_out->out, shm_out->out + kNumQHeads * kHeadDim);

    munmap(ring_mem, sizeof(RingT));
    munmap(shm_out, sizeof(SharedOut));
    return res;
}

TTFTResult run_zmq_ttft(const SharedKVSlabArena& prefill_arena, size_t total_pages, size_t pages_per_layer,
                        const std::vector<float>& q) {
    const char* endpoint = "ipc:///tmp/conveyor_kv_ttft_zmq.ipc";
    unlink("/tmp/conveyor_kv_ttft_zmq.ipc");

    struct SharedOut {
        double handoff_ms;
        double decode_ms;
        float out[kNumQHeads * kHeadDim];
    };
    auto* shm_out = static_cast<SharedOut*>(
        mmap(nullptr, sizeof(SharedOut), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));

    int ready_pipe[2];
    if (pipe(ready_pipe) != 0) std::abort();

    pid_t pid = fork();
    if (pid == 0) {
        // Decode PID: allocates its own local KV buffer (since ZMQ copies across processes)
        close(ready_pipe[0]);
        SharedKVSlabArena decode_arena(total_pages);
        decode_arena.prefault();

        void* ctx = zmq_ctx_new();
        void* pull = zmq_socket(ctx, ZMQ_PULL);
        int hwm = 1024;
        zmq_setsockopt(pull, ZMQ_RCVHWM, &hwm, sizeof(hwm));
        if (zmq_bind(pull, endpoint) != 0) _exit(2);

        std::vector<uint32_t> layer0_pt(pages_per_layer);
        for (size_t i = 0; i < pages_per_layer; ++i) layer0_pt[i] = static_cast<uint32_t>(i);

        char go = 1;
        if (write(ready_pipe[1], &go, 1) != 1) _exit(1);
        close(ready_pipe[1]);

        auto t0 = Clock::now();
        for (size_t i = 0; i < total_pages; ++i) {
            int rc = zmq_recv(pull, decode_arena.page_ptr(static_cast<uint32_t>(i)), kKVPageBytes, 0);
            if (rc != static_cast<int>(kKVPageBytes)) _exit(3);
        }
        auto t1 = Clock::now();

        paged_attention_decode_gqa4_4t(decode_arena, layer0_pt.data(), pages_per_layer, q.data(), shm_out->out);
        auto t2 = Clock::now();

        shm_out->handoff_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        shm_out->decode_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        zmq_close(pull);
        zmq_ctx_destroy(ctx);
        _exit(0);
    }

    // Prefill PID
    close(ready_pipe[1]);
    char go = 0;
    if (read(ready_pipe[0], &go, 1) != 1) std::abort();
    close(ready_pipe[0]);

    void* ctx = zmq_ctx_new();
    void* push = zmq_socket(ctx, ZMQ_PUSH);
    int hwm = 1024;
    zmq_setsockopt(push, ZMQ_SNDHWM, &hwm, sizeof(hwm));
    if (zmq_connect(push, endpoint) != 0) std::abort();

    auto t0 = Clock::now();
    for (size_t i = 0; i < total_pages; ++i) {
        int rc = zmq_send(push, prefill_arena.page_ptr(static_cast<uint32_t>(i)), kKVPageBytes, 0);
        if (rc != static_cast<int>(kKVPageBytes)) std::abort();
    }

    int status = 0;
    waitpid(pid, &status, 0);
    auto t1 = Clock::now();

    zmq_close(push);
    zmq_ctx_destroy(ctx);
    unlink("/tmp/conveyor_kv_ttft_zmq.ipc");

    TTFTResult res{};
    res.handoff_ms = shm_out->handoff_ms;
    res.decode_ms  = shm_out->decode_ms;
    res.total_ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.out_token.assign(shm_out->out, shm_out->out + kNumQHeads * kHeadDim);

    munmap(shm_out, sizeof(SharedOut));
    return res;
}

} // namespace

int main() {
    std::cout << "========================================================================\n";
    std::cout << " END-TO-END TTFT VERIFICATION: 32-Layer Llama-3-8B Prefill -> Decode\n";
    std::cout << " Measures: [KV Handoff (all 32 layers)] + [Layer-0 GQA-4 NEON Token #1]\n";
    std::cout << "========================================================================\n\n";

    std::vector<float> q(kNumQHeads * kHeadDim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = (static_cast<float>((i * 37) % 100) / 100.0f - 0.5f);
    }

    const size_t ctx_tokens[] = {2048, 8192}; // 256 MiB and 1.0 GiB KV-cache
    constexpr size_t kNumLayers = 32;

    std::cout << std::fixed;
    std::cout << "| Context | 32L KV Size | ZeroMQ Handoff | Conveyor-KV Handoff | ZeroMQ E2E TTFT | Conveyor-KV E2E TTFT | TTFT Speedup | Bit-Exact |\n";
    std::cout << "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";

    for (size_t tokens : ctx_tokens) {
        size_t pages_per_layer = tokens / kTokensPerPage;
        size_t total_pages = pages_per_layer * kNumLayers;
        double kv_gb = (static_cast<double>(total_pages) * static_cast<double>(kKVPageBytes)) / (1024.0 * 1024.0 * 1024.0);

        SharedKVSlabArena arena(total_pages);
        arena.prefault();
        populate_layer0_fp16(arena, pages_per_layer);

        auto res_conv = run_conveyor_ttft(arena, total_pages, pages_per_layer, q);
        auto res_zmq  = run_zmq_ttft(arena, total_pages, pages_per_layer, q);

        float max_diff = 0.0f;
        for (size_t i = 0; i < q.size(); ++i) {
            float d = std::fabs(res_conv.out_token[i] - res_zmq.out_token[i]);
            if (d > max_diff) max_diff = d;
        }

        std::cout << "| " << std::setw(5) << tokens
                  << " | " << std::setw(5) << std::setprecision(2) << kv_gb << " GiB"
                  << " | " << std::setw(8) << std::setprecision(2) << res_zmq.handoff_ms << " ms"
                  << " | " << std::setw(8) << std::setprecision(2) << res_conv.handoff_ms << " ms"
                  << " | " << std::setw(8) << std::setprecision(2) << res_zmq.total_ttft_ms << " ms"
                  << " | " << std::setw(8) << std::setprecision(2) << res_conv.total_ttft_ms << " ms"
                  << " | **" << std::setprecision(1) << (res_zmq.total_ttft_ms / res_conv.total_ttft_ms) << "x**"
                  << " | " << (max_diff == 0.0f ? "EXACT (0.0)" : "DIFF") << " |\n";

        if (max_diff != 0.0f) return 1;
    }

    return 0;
}
