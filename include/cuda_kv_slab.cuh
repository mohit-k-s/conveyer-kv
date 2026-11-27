#pragma once
#include "kv_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <sys/mman.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _cuda_err = (call);                                        \
        if (_cuda_err != cudaSuccess) {                                        \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_cuda_err));             \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

namespace conveyor_kv {

// Shared-memory handshake block for exporting a GPU VRAM slab via CUDA IPC
struct CudaIpcSlabExport {
    cudaIpcMemHandle_t mem_handle;
    size_t num_pages;
    size_t total_bytes;
    int owner_device;
};

// Enable P2P NVLink / PCIe direct access between src_dev and dst_dev if supported
inline bool try_enable_p2p(int src_dev, int dst_dev) {
    int can_access = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, dst_dev, src_dev));
    if (can_access) {
        CUDA_CHECK(cudaSetDevice(dst_dev));
        cudaError_t err = cudaDeviceEnablePeerAccess(src_dev, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            CUDA_CHECK(err);
        }
        return true;
    }
    return false;
}

} // namespace conveyor_kv
