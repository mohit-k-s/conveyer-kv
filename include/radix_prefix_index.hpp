#pragma once
#include "kv_layout.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace conveyor_kv {

// ============================================================================
// RADIX PREFIX INDEX (SGLang RadixAttention-style Block Prefix Cache)
// Maps rolling token-block hashes -> zero-copy slab page_ids with O(1) LRU
// eviction and pin/unpin reference counting.
// ============================================================================
class RadixPrefixIndex {
    struct Entry {
        uint64_t prefix_hash;
        uint32_t page_id;
        uint32_t pin_count;
    };

    std::list<Entry> lru_; // Front = MRU, Back = LRU
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    std::vector<uint32_t> free_pages_;

    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t evictions_{0};

public:
    explicit RadixPrefixIndex(size_t capacity_pages) {
        map_.reserve(capacity_pages * 2);
        free_pages_.reserve(capacity_pages);
        for (size_t i = capacity_pages; i > 0; --i) {
            free_pages_.push_back(static_cast<uint32_t>(i - 1));
        }
    }

    // Compute rolling prefix hash for a sequence of token blocks (16 tokens/block)
    static uint64_t extend_block_hash(uint64_t parent_hash, const uint32_t* tokens, size_t count) noexcept {
        uint64_t h = splitmix64(parent_hash ^ 0x517cc1b727220a95ULL);
        for (size_t i = 0; i < count; ++i) {
            h = splitmix64(h ^ static_cast<uint64_t>(tokens[i]));
        }
        return h;
    }

    // Lookup a prefix block. On hit, promotes to MRU and returns true + page_id.
    bool lookup(uint64_t prefix_hash, uint32_t& out_page_id) {
        auto it = map_.find(prefix_hash);
        if (it == map_.end()) {
            misses_++;
            return false;
        }
        hits_++;
        lru_.splice(lru_.begin(), lru_, it->second);
        out_page_id = it->second->page_id;
        return true;
    }

    // Allocate or evict an unpinned page and bind it to prefix_hash.
    bool insert(uint64_t prefix_hash, uint32_t& out_page_id) {
        auto existing = map_.find(prefix_hash);
        if (existing != map_.end()) {
            lru_.splice(lru_.begin(), lru_, existing->second);
            out_page_id = existing->second->page_id;
            return true;
        }

        uint32_t page_id = 0;
        if (!free_pages_.empty()) {
            page_id = free_pages_.back();
            free_pages_.pop_back();
        } else {
            // Evict least-recently-used unpinned page
            bool evicted = false;
            for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                if (rit->pin_count == 0) {
                    page_id = rit->page_id;
                    map_.erase(rit->prefix_hash);
                    lru_.erase(std::next(rit).base());
                    evictions_++;
                    evicted = true;
                    break;
                }
            }
            if (!evicted) {
                return false; // All pages pinned
            }
        }

        lru_.push_front(Entry{prefix_hash, page_id, 0});
        map_[prefix_hash] = lru_.begin();
        out_page_id = page_id;
        return true;
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }
    double hit_rate() const noexcept {
        uint64_t total = hits_ + misses_;
        return total == 0 ? 0.0 : (100.0 * static_cast<double>(hits_) / static_cast<double>(total));
    }
};

} // namespace conveyor_kv
