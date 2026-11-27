#!/usr/bin/env python3
"""Exhaustive BFS state-space model checker for ConveyorKV.tla.

Explores 100% of reachable interleavings of the two-level lock-free
Disaggregated Prefill -> Decode KV-Cache Handoff protocol:
  - SharedKVSlabArena atomic page-ownership backpressure (slab_state)
  - ConveyorRing<KVPageDescriptor> cache-line-fused sequence handoff (ring_seq)

Verifies:
  1. NoSlabDataRace: Prefill and Decode never access the same 64 KiB KV page concurrently
  2. NoRingDataRace: Prefill and Decode never access the same ConveyorRing slot concurrently
  3. ExactKVDelivery: Every KV page is delivered in exact 1..MaxPages FIFO order with zero corruption
  4. DeadlockFreedom: Every non-terminal state has at least one enabled transition
  5. Termination: Unique terminal state reached with all MaxPages KV pages verified
"""
from collections import deque


def model_check(ring_cap: int, num_pages: int, max_pages: int):
    init = (
        (0,) * num_pages,  # slab_state
        (0,) * num_pages,  # slab_data
        (0,) * ring_cap,   # ring_seq
        (0,) * ring_cap,   # ring_desc
        0, "wait_slab",    # p_idx, p_pc
        0, "poll_ring", 0, 0,  # c_idx, c_pc, c_page, c_val
        0,                 # delivered_count
    )
    visited = {init}
    q = deque([init])
    transitions = 0
    terminal_states = 0

    while q:
        state = q.popleft()
        (slab_state, slab_data, ring_seq, ring_desc,
         p_idx, p_pc, c_idx, c_pc, c_page, c_val, deliv) = state

        # Invariant 1: NoSlabDataRace
        if p_pc in ("write_slab", "mark_slab") and c_pc in ("read_slab", "release_slab"):
            assert (p_idx % num_pages) != c_page, f"SLAB DATA RACE in state {state}"

        # Invariant 2: NoRingDataRace
        if p_pc in ("write_ring", "publish_ring") and c_pc in ("read_ring", "release_ring"):
            assert (p_idx % ring_cap) != (c_idx % ring_cap), f"RING DATA RACE in state {state}"

        # Terminal state check
        if p_idx == max_pages and c_idx == max_pages and p_pc == "wait_slab" and c_pc == "poll_ring":
            assert deliv == max_pages, f"INCOMPLETE DELIVERY in terminal state {state}"
            terminal_states += 1
            continue

        next_states = []
        p_page = p_idx % num_pages
        p_slot, p_lap = p_idx % ring_cap, p_idx // ring_cap
        c_slot, c_lap = c_idx % ring_cap, c_idx // ring_cap

        # Prefill Worker (Producer) transitions
        if p_pc == "wait_slab" and p_idx < max_pages and slab_state[p_page] == 0:
            next_states.append((slab_state, slab_data, ring_seq, ring_desc,
                                p_idx, "write_slab", c_idx, c_pc, c_page, c_val, deliv))
        elif p_pc == "write_slab":
            sd = list(slab_data); sd[p_page] = p_idx + 1
            next_states.append((slab_state, tuple(sd), ring_seq, ring_desc,
                                p_idx, "mark_slab", c_idx, c_pc, c_page, c_val, deliv))
        elif p_pc == "mark_slab":
            ss = list(slab_state); ss[p_page] = 1
            next_states.append((tuple(ss), slab_data, ring_seq, ring_desc,
                                p_idx, "poll_ring", c_idx, c_pc, c_page, c_val, deliv))
        elif p_pc == "poll_ring" and ring_seq[p_slot] == 2 * p_lap:
            next_states.append((slab_state, slab_data, ring_seq, ring_desc,
                                p_idx, "write_ring", c_idx, c_pc, c_page, c_val, deliv))
        elif p_pc == "write_ring":
            rd = list(ring_desc); rd[p_slot] = p_page
            next_states.append((slab_state, slab_data, ring_seq, tuple(rd),
                                p_idx, "publish_ring", c_idx, c_pc, c_page, c_val, deliv))
        elif p_pc == "publish_ring":
            rs = list(ring_seq); rs[p_slot] = 2 * p_lap + 1
            next_states.append((slab_state, slab_data, tuple(rs), ring_desc,
                                p_idx + 1, "wait_slab", c_idx, c_pc, c_page, c_val, deliv))

        # Decode Worker (Consumer) transitions
        if c_pc == "poll_ring" and c_idx < max_pages and ring_seq[c_slot] == 2 * c_lap + 1:
            next_states.append((slab_state, slab_data, ring_seq, ring_desc,
                                p_idx, p_pc, c_idx, "read_ring", c_page, c_val, deliv))
        elif c_pc == "read_ring":
            next_states.append((slab_state, slab_data, ring_seq, ring_desc,
                                p_idx, p_pc, c_idx, "release_ring", ring_desc[c_slot], c_val, deliv))
        elif c_pc == "release_ring":
            rs = list(ring_seq); rs[c_slot] = 2 * (c_lap + 1)
            next_states.append((slab_state, slab_data, tuple(rs), ring_desc,
                                p_idx, p_pc, c_idx, "read_slab", c_page, c_val, deliv))
        elif c_pc == "read_slab":
            next_states.append((slab_state, slab_data, ring_seq, ring_desc,
                                p_idx, p_pc, c_idx, "release_slab", c_page, slab_data[c_page], deliv))
        elif c_pc == "release_slab":
            # Invariant 3: ExactKVDelivery
            assert c_val == deliv + 1, f"EXACT KV VIOLATION: expected {deliv + 1}, got {c_val}"
            ss = list(slab_state); ss[c_page] = 0
            next_states.append((tuple(ss), slab_data, ring_seq, ring_desc,
                                p_idx, p_pc, c_idx + 1, "poll_ring", c_page, c_val, deliv + 1))

        # Invariant 4: DeadlockFreedom
        assert next_states, f"DEADLOCK in non-terminal state {state}"

        for ns in next_states:
            transitions += 1
            if ns not in visited:
                visited.add(ns)
                q.append(ns)

    assert terminal_states == 1, f"Expected 1 terminal state, got {terminal_states}"
    print(f"PASS [RingCap={ring_cap}, SlabPages={num_pages}, MaxPages={max_pages}]: "
          f"{len(visited):,} distinct states | {transitions:,} transitions | "
          f"0 slab races | 0 ring races | 0 deadlocks | 100% Exact KV")


if __name__ == "__main__":
    # Includes NumPages < RingCap (exact wrap-around backpressure regime)
    for rcap, npages, mpages in [(2, 1, 6), (4, 2, 8), (2, 2, 8)]:
        model_check(rcap, npages, mpages)
