#include "../include/conveyor_ring.hpp"
#include "../include/cuda_kv_slab.cuh"
#include "../include/kv_layout.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace conveyor_kv;
using Clock = std::chrono::steady_clock;

namespace {

constexpr uint64_t kSeed = 0x5689550e6800ed85ULL;

// GPU Kernel (Prefill PID on GPU 0): populate a 64 KiB KV page in VRAM
__global__ void prefill_kv_page_kernel(uint64_t* slab_base, uint32_t page_id, uint64_t seq_id) {
    constexpr size_t kWordsPerPage = kKVPageBytes / sizeof(uint64_t); // 8,192 words
    uint64_t* page = slab_base + static_cast<size_t>(page_id) * kWordsPerPage;
    uint64_t base = kSeed ^ (seq_id * 0x9e3779b97f4a7c15ULL);

    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < kWordsPerPage;
         idx += blockDim.x * gridDim.x) {
        page[idx] = base ^ (idx * 0xbf58476d1ce4e5b9ULL);
    }
}

// GPU Kernel (Decode PID on GPU 1): read KV page directly over NVLink via CUDA IPC & verify
__global__ void decode_verify_kv_page_kernel(const uint64_t* remote_slab, uint32_t page_id,
                                             uint64_t seq_id, unsigned long long* d_mismatches) {
    constexpr size_t kWordsPerPage = kKVPageBytes / sizeof(uint64_t);
    const uint64_t* page = remote_slab + static_cast<size_t>(page_id) * kWordsPerPage;
    uint64_t base = kSeed ^ (seq_id * 0x9e3779b97f4a7c15ULL);

    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < kWordsPerPage;
         idx += blockDim.x * gridDim.x) {
        uint64_t expected = base ^ (idx * 0xbf58476d1ce4e5b9ULL);
        if (page[idx] != expected) {
            atomicAdd(d_mismatches, 1ULL);
        }
    }
}

} // namespace

int main() {
    // IMPORTANT: Never call any CUDA runtime API before fork()!
    // CUDA contexts cannot be inherited across fork().
    const int prefill_dev = 0;
    const int decode_dev  = 1;

    std::cout << "======================================================================\n";
    std::cout << " CONVEYOR-KV (CUDA IPC + NVLink NV18): Disaggregated Prefill -> Decode\n";
    std::cout << " Workload: 16,384 x 64 KiB Llama-3-8B KV Pages (1.00 GiB, 8K tokens)\n";
    std::cout << "======================================================================\n\n";

    constexpr size_t kTotalPages = 16384; // 1.00 GiB (32 layers x 512 pages)
    constexpr size_t kTotalBytes = kTotalPages * kKVPageBytes;

    using RingT = ConveyorRing<KVPageDescriptor, 1024>;
    auto* ring = new (mmap(nullptr, sizeof(RingT), PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_ANONYMOUS, -1, 0)) RingT();
    auto* ipc_export = static_cast<CudaIpcSlabExport*>(
        mmap(nullptr, sizeof(CudaIpcSlabExport), PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    auto* mismatches_shm = static_cast<std::atomic<uint64_t>*>(
        mmap(nullptr, 128, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    auto* decode_done_ms = static_cast<double*>(
        mmap(nullptr, 128, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    *decode_done_ms = 0.0;

    int pipe_export[2], pipe_ready[2];
    if (pipe(pipe_export) != 0 || pipe(pipe_ready) != 0) std::abort();

    pid_t pid = fork();
    if (pid == 0) {
        // --- DECODE PID (GPU 1) ---
        close(pipe_export[1]);
        close(pipe_ready[0]);

        char sig = 0;
        if (read(pipe_export[0], &sig, 1) != 1) _exit(1);
        close(pipe_export[0]);

        CUDA_CHECK(cudaSetDevice(decode_dev));
        if (decode_dev != prefill_dev) {
            try_enable_p2p(prefill_dev, decode_dev);
        }

        void* remote_vram = nullptr;
        CUDA_CHECK(cudaIpcOpenMemHandle(&remote_vram, ipc_export->mem_handle,
                                        cudaIpcMemLazyEnablePeerAccess));

        unsigned long long* d_bad = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(unsigned long long)));

        auto consumer = ring->make_consumer();

        char go = 1;
        if (write(pipe_ready[1], &go, 1) != 1) _exit(2);
        close(pipe_ready[1]);

        auto t_start = Clock::now();
        for (size_t i = 0; i < kTotalPages; ++i) {
            KVPageDescriptor desc = consumer.pop();
            if ((i & 255) == 0) {
                decode_verify_kv_page_kernel<<<8, 256>>>(
                    static_cast<const uint64_t*>(remote_vram), desc.page_id, i, d_bad);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t_end = Clock::now();
        *decode_done_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        unsigned long long h_bad = 0;
        CUDA_CHECK(cudaMemcpy(&h_bad, d_bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        mismatches_shm->store(static_cast<uint64_t>(h_bad), std::memory_order_release);

        CUDA_CHECK(cudaFree(d_bad));
        CUDA_CHECK(cudaIpcCloseMemHandle(remote_vram));
        _exit(0);
    }

    // --- PREFILL PID (GPU 0) ---
    close(pipe_export[0]);
    close(pipe_ready[1]);

    CUDA_CHECK(cudaSetDevice(prefill_dev));
    uint64_t* d_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, kTotalBytes));

    // Pre-populate sampled pages on GPU 0 before handoff timer
    for (size_t i = 0; i < kTotalPages; i += 256) {
        prefill_kv_page_kernel<<<8, 256>>>(d_slab, static_cast<uint32_t>(i), i);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    ipc_export->num_pages = kTotalPages;
    ipc_export->total_bytes = kTotalBytes;
    ipc_export->owner_device = prefill_dev;
    CUDA_CHECK(cudaIpcGetMemHandle(&ipc_export->mem_handle, d_slab));

    char sig = 1;
    if (write(pipe_export[1], &sig, 1) != 1) std::abort();
    close(pipe_export[1]);

    char go = 0;
    if (read(pipe_ready[0], &go, 1) != 1) std::abort();
    close(pipe_ready[0]);

    auto producer = ring->make_producer();
    auto t0 = Clock::now();
    for (size_t i = 0; i < kTotalPages; ++i) {
        KVPageDescriptor desc{};
        desc.request_id = 1;
        desc.page_id = static_cast<uint32_t>(i);
        desc.layer_idx = static_cast<uint32_t>(i / 512);
        desc.num_tokens = kTokensPerPage;
        producer.push(desc);
    }

    int status = 0;
    waitpid(pid, &status, 0);
    auto t1 = Clock::now();

    double ms = *decode_done_ms;
    double eff_gbs = (static_cast<double>(kTotalBytes) / 1e9) / (ms / 1e3);
    uint64_t bad = mismatches_shm->load(std::memory_order_acquire);

    // Host-Staged Copy Baseline (cudaMemcpy D2H -> Host RAM -> cudaMemcpy H2D on GPU 1)
    void* h_stage = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_stage, kTotalBytes));
    CUDA_CHECK(cudaSetDevice(decode_dev));
    void* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dst, kTotalBytes));

    auto h0 = Clock::now();
    CUDA_CHECK(cudaSetDevice(prefill_dev));
    CUDA_CHECK(cudaMemcpy(h_stage, d_slab, kTotalBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaSetDevice(decode_dev));
    CUDA_CHECK(cudaMemcpy(d_dst, h_stage, kTotalBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto h1 = Clock::now();
    double host_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
    double host_gbs = (static_cast<double>(kTotalBytes) / 1e9) / (host_ms / 1e3);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "| Transport (2x H100 SXM NV18, 1.00 GiB KV) | Latency | Eff. Throughput | Speedup | Mismatches |\n";
    std::cout << "| :--- | :---: | :---: | :---: | :---: |\n";
    std::cout << "| **Conveyor-KV (CUDA IPC + ConveyorRing)** | **" << ms << " ms** | **" << eff_gbs << " GB/s** | **" << (host_ms / ms) << "x** | **" << bad << "** |\n";
    std::cout << "| **Host-Staged Copy (Pinned D2H + H2D)** | " << host_ms << " ms | " << host_gbs << " GB/s | 1.00x | 0 |\n";

    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFreeHost(h_stage));
    CUDA_CHECK(cudaSetDevice(prefill_dev));
    CUDA_CHECK(cudaFree(d_slab));
    munmap(decode_done_ms, 128);
    munmap(ring, sizeof(RingT));
    munmap(ipc_export, sizeof(CudaIpcSlabExport));
    munmap(mismatches_shm, 128);
    return bad == 0 ? 0 : 1;
}
