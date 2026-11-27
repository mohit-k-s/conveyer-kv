#include "../include/conveyor_ring.hpp"
#include "../include/cuda_kv_slab.cuh"
#include "../include/kv_layout.hpp"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace conveyor_kv;

struct ShmChannel {
    ConveyorRing<KVPageDescriptor, 1024> ring;
    cudaIpcMemHandle_t mem_handle;
    size_t slab_bytes;
    int owner_dev;
    std::atomic<uint32_t> handle_ready{0};
    uint64_t prod_idx{0};
    uint64_t cons_idx{0};
};

extern "C" {

void* ckv_create_shm(const char* name) {
    shm_unlink(name);
    int fd = shm_open(name, O_CREAT | O_RDWR, 0666);
    if (fd < 0) return nullptr;
    if (ftruncate(fd, sizeof(ShmChannel)) != 0) { close(fd); return nullptr; }
    void* ptr = mmap(nullptr, sizeof(ShmChannel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return nullptr;
    auto* ch = new (ptr) ShmChannel();
    return ch;
}

void* ckv_open_shm(const char* name) {
    int fd = shm_open(name, O_RDWR, 0666);
    if (fd < 0) return nullptr;
    void* ptr = mmap(nullptr, sizeof(ShmChannel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return nullptr;
    return ptr;
}

void ckv_close_shm(void* ptr, const char* name, int unlink_flag) {
    if (ptr) munmap(ptr, sizeof(ShmChannel));
    if (unlink_flag && name) shm_unlink(name);
}

void ckv_export_gpu_slab(void* ptr, void* d_ptr, size_t nbytes, int dev) {
    auto* ch = static_cast<ShmChannel*>(ptr);
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaIpcGetMemHandle(&ch->mem_handle, d_ptr));
    ch->slab_bytes = nbytes;
    ch->owner_dev = dev;
    ch->handle_ready.store(1, std::memory_order_release);
}

void* ckv_import_gpu_slab(void* ptr, int dev) {
    auto* ch = static_cast<ShmChannel*>(ptr);
    while (ch->handle_ready.load(std::memory_order_acquire) == 0) {
        CPU_RELAX();
    }
    CUDA_CHECK(cudaSetDevice(dev));
    if (dev != ch->owner_dev) {
        try_enable_p2p(ch->owner_dev, dev);
    }
    void* remote_ptr = nullptr;
    CUDA_CHECK(cudaIpcOpenMemHandle(&remote_ptr, ch->mem_handle, cudaIpcMemLazyEnablePeerAccess));
    return remote_ptr;
}

void ckv_release_gpu_slab(void* remote_ptr) {
    if (remote_ptr) CUDA_CHECK(cudaIpcCloseMemHandle(remote_ptr));
}

void ckv_push_desc(void* ptr, uint64_t req_id, uint32_t layer_idx, uint32_t page_id, uint32_t num_tokens) {
    auto* ch = static_cast<ShmChannel*>(ptr);
    // Stateful single-producer push using ConveyorRing's exact parity-lap protocol
    // (delegated via placement-constructed producer or direct index)
    static thread_local ConveyorRing<KVPageDescriptor, 1024>::Producer* prod = nullptr;
    static thread_local ShmChannel* last_ch = nullptr;
    if (last_ch != ch) {
        delete prod;
        prod = new ConveyorRing<KVPageDescriptor, 1024>::Producer(ch->ring);
        last_ch = ch;
    }
    KVPageDescriptor d{};
    d.request_id = req_id;
    d.layer_idx = layer_idx;
    d.page_id = page_id;
    d.num_tokens = num_tokens;
    prod->push(d);
}

void ckv_pop_desc(void* ptr, uint64_t* req_id, uint32_t* layer_idx, uint32_t* page_id, uint32_t* num_tokens) {
    auto* ch = static_cast<ShmChannel*>(ptr);
    static thread_local ConveyorRing<KVPageDescriptor, 1024>::Consumer* cons = nullptr;
    static thread_local ShmChannel* last_ch = nullptr;
    if (last_ch != ch) {
        delete cons;
        cons = new ConveyorRing<KVPageDescriptor, 1024>::Consumer(ch->ring);
        last_ch = ch;
    }
    KVPageDescriptor d = cons->pop();
    *req_id = d.request_id;
    *layer_idx = d.layer_idx;
    *page_id = d.page_id;
    *num_tokens = d.num_tokens;
}

} // extern "C"
