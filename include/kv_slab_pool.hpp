#pragma once
#include "kv_layout.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sys/mman.h>

namespace conveyor_kv {

// ============================================================================
// SHARED-MEMORY KV SLAB ARENA (Zero-Copy across Prefill & Decode PIDs)
// Backed by anonymous MAP_SHARED mmap (or shm_open) with 64 KiB page alignment.
// ============================================================================
class SharedKVSlabArena {
public:
    struct alignas(128) PageMeta {
        std::atomic<uint32_t> refcount{0};
        std::atomic<uint32_t> state{0}; // 0=free, 1=writing, 2=ready
        uint64_t block_hash{0};
    };

private:
    size_t num_pages_{0};
    size_t total_bytes_{0};
    uint8_t* base_{nullptr};
    PageMeta* meta_{nullptr};
    uint8_t* data_{nullptr};

public:
    explicit SharedKVSlabArena(size_t num_pages) : num_pages_(num_pages) {
        const size_t meta_bytes = ((num_pages * sizeof(PageMeta)) + 65535ULL) & ~65535ULL;
        const size_t data_bytes = num_pages * kKVPageBytes;
        total_bytes_ = meta_bytes + data_bytes;

        void* ptr = mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("mmap failed for SharedKVSlabArena");
        }

        base_ = static_cast<uint8_t*>(ptr);
        meta_ = reinterpret_cast<PageMeta*>(base_);
        data_ = base_ + meta_bytes;

        for (size_t i = 0; i < num_pages_; ++i) {
            meta_[i].refcount.store(0, std::memory_order_relaxed);
            meta_[i].state.store(0, std::memory_order_relaxed);
            meta_[i].block_hash = 0;
        }
    }

    ~SharedKVSlabArena() {
        if (base_ != nullptr) {
            munmap(base_, total_bytes_);
        }
    }

    SharedKVSlabArena(const SharedKVSlabArena&) = delete;
    SharedKVSlabArena& operator=(const SharedKVSlabArena&) = delete;

    inline size_t num_pages() const noexcept { return num_pages_; }
    inline size_t total_bytes() const noexcept { return total_bytes_; }

    inline uint8_t* page_ptr(uint32_t page_id) noexcept {
        return data_ + (static_cast<size_t>(page_id) * kKVPageBytes);
    }

    inline const uint8_t* page_ptr(uint32_t page_id) const noexcept {
        return data_ + (static_cast<size_t>(page_id) * kKVPageBytes);
    }

    inline PageMeta& page_meta(uint32_t page_id) noexcept {
        return meta_[page_id];
    }

    // Pre-fault all pages so benchmark measures steady-state memory bandwidth,
    // not OS page-fault latency.
    void prefault() noexcept {
        for (size_t i = 0; i < num_pages_; ++i) {
            uint8_t* p = page_ptr(static_cast<uint32_t>(i));
            for (size_t off = 0; off < kKVPageBytes; off += 16384) {
                p[off] = 0;
            }
        }
    }
};

} // namespace conveyor_kv
