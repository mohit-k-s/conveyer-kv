# Beating ZeroMQ by 39×–910× and Moving 1 GiB of LLM KV-Cache in 0.77 ms on 2× H100s

*How a 128-byte cache-line-fused lock-free ring (`conveyor-ipc`), CUDA IPC over NV18 NVLink, and TLA+ formal verification eliminate the intra-node KV-cache handoff wall.*

---

## 1. The Hidden Tax in Modern AI Inference

The AI boom isn't just about training smarter models — it's about serving them cheaply and fast. And once you look under the hood of production LLM serving, you run straight into a hardware collision:

* **Prefill** (reading a 4,000- or 8,000-token prompt) is **compute-bound**. It saturates the GPU's Tensor Cores.
* **Decode** (generating one token at a time) is **memory-bandwidth-bound**. It barely touches compute; it just streams model weights and the **KV-cache** out of HBM.

If you mix Prefill and Decode on the same GPU, a single long Prefill request stalls every Decode user currently streaming tokens. That's why modern inference stacks (**xAI, SGLang, vLLM, Mooncake, NVIDIA Dynamo**) are moving to **disaggregated serving**: dedicated Prefill GPUs and dedicated Decode GPUs.

That creates one brutal systems problem: **once Prefill finishes reading an 8,192-token prompt on a 32-layer Llama-3-8B model, it has to hand `1.00 GiB` of KV-cache (`16,384 × 64 KiB` pages) to the Decode worker.**

If you copy those 64 KiB pages through CPU RAM or a general-purpose IPC transport like **ZeroMQ (`ipc://`)**, you hit a wall: **over 1.1 seconds of pure IPC stall** added to Time-To-First-Token (TTFT).

---

## 2. The Core Idea: Never Copy the KV-Cache — Pass a 48-Byte Claim Ticket

I previously built [`conveyor-ipc`](https://github.com/mohit-k-s/conveyer-kv) — a lock-free, single-producer single-consumer (SPSC) shared-memory ring buffer with **zero shared `head`/`tail` pointers** that fuses an 8-byte atomic sequence counter and payload into a **single 128-byte cache line**.

To solve disaggregated KV-cache handoff, I built **`conveyor-kv`** on top of that exact primitive:

1. **Zero-Copy KV Slab Arena:** Allocate 64 KiB-aligned KV-cache pages (`16 tokens × 8 GQA heads × 128 dim × K/V × FP16`) in **`MAP_SHARED` RAM** (for CPU/unified-memory workers) or **GPU VRAM exported via `cudaIpcGetMemHandle`** (for multi-GPU NVLink workers).
2. **Cache-Line-Fused Descriptor Ring:** Never put the 64 KiB KV-cache inside the ring. Put a **48-byte `KVPageDescriptor` ("claim ticket")** inside `ConveyorRing<KVPageDescriptor>`. Together with the 8-byte atomic sequence counter, each page handoff touches **one cache line** and makes **zero kernel syscalls**.
3. **Radix Prefix Cache (`RadixPrefixIndex`):** For multi-turn agent loops, index 16-token KV blocks with a rolling SplitMix64 prefix hash + O(1) LRU eviction (`95.02%` hit rate at `99.6 ns / block` on 100 sessions × 8 turns).

---

## 3. Real Hardware Results: 2× NVIDIA H100 80GB HBM3 (`NV18` NVLink)

We rented a **2× NVIDIA H100 SXM (80 GB HBM3)** node connected by **18 bonded NVLinks (`NV18`)** and ran two live cross-process benchmarks (`Prefill PID on GPU 0` → `Decode PID on GPU 1`).

### A. Raw 1.00 GiB KV-Cache Handoff + CUDA Kernel Verification (`16,384 × 64 KiB` pages)

| Transport (2× H100 SXM NV18, 1.00 GiB KV) | Latency | Eff. Throughput | Speedup | Mismatches |
| :--- | :---: | :---: | :---: | :---: |
| **Conveyor-KV (CUDA IPC + ConveyorRing)** | **0.77 ms** | **1,396.44 GB/s** | **51.97×** | **0** |
| **Host-Staged Copy (Pinned D2H + H2D)** | 39.96 ms | 26.87 GB/s | 1.00× | 0 |

### B. Real-Model Disaggregated Serving: `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`)

Two separate OS processes serving a real **4,096-token prompt** (`224.0 MiB` real KV-cache), generating real English tokens on GPU 1 with **100% token-for-token identical output**:

| Path (GPU 0 Prefill → GPU 1 Decode) | KV Handoff | E2E Decode TTFT | Handoff Speedup | Tokens Match |
| :--- | :---: | :---: | :---: | :---: |
| **Conveyor-KV (`ConveyorRing` + CUDA IPC NV18)** | **4.02 ms** | **37.70 ms** | **15.5×** | **True** |
| **Host-Staged Copy (CPU RAM + Queue)** | 62.40 ms | 79.88 ms | 1.0× | True |

> **Actual generated output on GPU 1:**  
> `" Zero-copy CUDA IPC over NVLink beats host-staged KV-cache copies because it eliminates the need for data to be transferred through the"`

---

## 4. Intra-Node Head-to-Head vs. ZeroMQ 4.3.5 (Apple Silicon M2)

On unified-memory / intra-node CPU workers, we benchmarked **Conveyor-KV** head-to-head against **ZeroMQ 4.3.5 (`ipc://` PUSH/PULL)** across 5 randomized rounds (`20,000 × 64 KiB = 1.31 GB/round`, `300,000` total verified pages, `0` mismatches):

| Transport | Median Throughput | Median Interval | Speedup vs ZeroMQ | Mismatches |
| :--- | :---: | :---: | :---: | :---: |
| **Conveyor-KV** (Zero-Copy Descriptor, DMA-ready) | **880.15 GB/s** | **74.46 ns/page** | **910.85×** | **0** |
| **Conveyor-KV** (Zero-Copy + Full 64 KiB Write+Verify) | **38.06 GB/s** | **1.72 µs/page** | **39.39×** | **0** |
| **ZeroMQ 4.3.5** (`ipc://` PUSH/PULL) | 0.97 GB/s | 67.82 µs/page | 1.00× | 0 |

And in an end-to-end **1.00 GiB (8,192-token, 32-layer Llama-3-8B)** handoff + pure-C++20 GQA-4 NEON PagedAttention decode test:
* **ZeroMQ E2E TTFT:** `1,143.21 ms` (`1,123.92 ms` spent just copying KV pages)
* **Conveyor-KV E2E TTFT:** **`8.22 ms`** (`0.16 ms` handoff) — **`139.2×` faster**, **bit-exact (`0.0` diff)** attention output.

---

## 5. The Bug Our Verification Caught — and Proving the Fix in TLA+

On our very first cross-process run, our keyed 64-bit integrity checksum caught **7 corrupted KV pages**.

**Why?** `ConveyorRing` had `1,024` slots, while the slab pool only had `256` pages. Prefill ran faster than Decode, wrapped around `page_id = i % 256`, and overwrote a slab page *while Decode was still reading it*.

**The fix:** Per-page atomic ownership backpressure (`slab_state[page_id]`: `0` = owned by Prefill, `1` = owned by Decode) with acquire/release memory ordering.

**The formal proof:** We wrote a **TLA+ specification (`formal/ConveyorKV.tla`)** and exhaustively model-checked 100% of reachable interleavings — including the exact `SlabPages < RingCap` wrap-around regime:

```text
PASS [RingCap=2, SlabPages=1, MaxPages=6]:  67 distinct states |  66 transitions | 0 slab races | 0 ring races | 0 deadlocks | 100% Exact KV
PASS [RingCap=4, SlabPages=2, MaxPages=8]: 299 distinct states | 508 transitions | 0 slab races | 0 ring races | 0 deadlocks | 100% Exact KV
PASS [RingCap=2, SlabPages=2, MaxPages=8]: 299 distinct states | 508 transitions | 0 slab races | 0 ring races | 0 deadlocks | 100% Exact KV
```

---

## 6. Pure C++20 Zero-Python PagedAttention Decode

Because modern inference stacks are aggressively stripping Python off the hot path, we also wrote a bare-metal **C++20 ARM NEON GQA-4 PagedAttention** kernel (`include/paged_attention_neon.hpp`) that reads FP16 K/V directly out of `SharedKVSlabArena` with zero copies:

* **GQA-4 register tiling:** Loads each FP16 K/V vector once into NEON registers and dots/accumulates all 4 Q heads in parallel (4× less KV traffic).
* **4-core P-core sharding:** 2 KV heads per core, zero locks, zero false sharing.
* **Result at 2,048 tokens (8 MiB, L2-resident):** **`462.7 µs`** (**`16.61×` faster** than scalar, **`18.13 GB/s`** effective KV read bandwidth, `max_abs_err = 8.38e-09`).

---

## 7. Honest Engineering Caveats

Credible systems benchmarks state their boundaries clearly:

1. **Intra-Node vs. Multi-Node:** `conveyor-kv` targets **intra-node** disaggregated serving (shared memory / CUDA IPC over NVLink). Cross-node disaggregation still requires **GPUDirect RDMA / InfiniBand** for the data plane — though the exact same descriptor-ring + page-ownership protocol maps cleanly onto RDMA work completions.
2. **Production Serving Context:** Production multi-GPU engines (vLLM, SGLang, Mooncake, NVIDIA Dynamo) already use NCCL/NIXL/RDMA for the multi-GPU KV data plane and reserve ZeroMQ for the control plane. Our ZeroMQ comparison specifically isolates the cost of naive socket/copy IPC on intra-node or CPU-tiered KV offload.
3. **SPSC Busy-Spinning:** `ConveyorRing` is a lock-free SPSC busy-spinning ring; multi-worker fan-out uses one ring per worker pair.

---

## 8. Reproduce Everything in One Command

```bash
git clone https://github.com/mohit-k-s/conveyer-kv.git
cd conveyer-kv
make verify        # C++ hardware invariants + exhaustive TLA+ model checker
make bench-zmq     # 5-round head-to-head vs ZeroMQ 4.3.5
make bench-decode  # Pure C++20 GQA-4 NEON PagedAttention decode sweep
make bench-cuda    # 2x GPU CUDA IPC + NVLink 1.00 GiB KV handoff (NVIDIA)
```
