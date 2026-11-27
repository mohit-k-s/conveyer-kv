--------------------------- MODULE ConveyorKV ---------------------------
EXTENDS Naturals, Sequences

\* ============================================================================
\* Formal TLA+ Specification of Conveyor-KV:
\* Zero-Copy Disaggregated Prefill -> Decode KV-Cache Handoff Protocol
\*
\* Models the two-level lock-free handoff:
\*   1. SharedKVSlabArena: slab_state[p] \in {0=PrefillOwned, 1=DecodeOwned}
\*   2. ConveyorRing<KVPageDescriptor>: ring_seq[s], ring_desc[s]
\*
\* Crucially verifies safety & deadlock-freedom even when NumPages < RingCap
\* (the exact wrap-around regime where missing slab backpressure causes races).
\* ============================================================================

CONSTANTS RingCap, NumPages, MaxPages
ASSUME RingCap \in Nat \ {0}
ASSUME NumPages \in Nat \ {0}

VARIABLES
    \* SharedKVSlabArena state
    slab_state, \* [0..NumPages-1] -> {0, 1} (0=free/prefill, 1=decode)
    slab_data,  \* [0..NumPages-1] -> Nat (KV page content ID)

    \* ConveyorRing<KVPageDescriptor> state
    ring_seq,   \* [0..RingCap-1] -> Nat
    ring_desc,  \* [0..RingCap-1] -> page_id

    \* Prefill Worker (Producer) private registers
    p_idx,
    p_pc,       \* "wait_slab" | "write_slab" | "mark_slab" | "poll_ring" | "write_ring" | "publish_ring"

    \* Decode Worker (Consumer) private registers
    c_idx,
    c_pc,       \* "poll_ring" | "read_ring" | "release_ring" | "read_slab" | "release_slab"
    c_page,     \* Local descriptor page_id
    c_val,      \* Local KV page value read from slab
    delivered   \* Sequence of verified KV page IDs

vars == <<slab_state, slab_data, ring_seq, ring_desc, p_idx, p_pc, c_idx, c_pc, c_page, c_val, delivered>>

Slot(i) == i % RingCap
Lap(i)  == i \div RingCap
Page(i) == i % NumPages

Init ==
    /\ slab_state = [p \in 0..(NumPages - 1) |-> 0]
    /\ slab_data  = [p \in 0..(NumPages - 1) |-> 0]
    /\ ring_seq   = [s \in 0..(RingCap - 1)  |-> 0]
    /\ ring_desc  = [s \in 0..(RingCap - 1)  |-> 0]
    /\ p_idx = 0
    /\ p_pc  = "wait_slab"
    /\ c_idx = 0
    /\ c_pc  = "poll_ring"
    /\ c_page = 0
    /\ c_val  = 0
    /\ delivered = <<>>

\* --- Prefill Worker (Producer) ---
PrefillWaitSlab ==
    /\ p_pc = "wait_slab"
    /\ p_idx < MaxPages
    /\ slab_state[Page(p_idx)] = 0
    /\ p_pc' = "write_slab"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, ring_desc, p_idx, c_idx, c_pc, c_page, c_val, delivered>>

PrefillWriteSlab ==
    /\ p_pc = "write_slab"
    /\ slab_data' = [slab_data EXCEPT ![Page(p_idx)] = p_idx + 1]
    /\ p_pc' = "mark_slab"
    /\ UNCHANGED <<slab_state, ring_seq, ring_desc, p_idx, c_idx, c_pc, c_page, c_val, delivered>>

PrefillMarkSlab ==
    /\ p_pc = "mark_slab"
    /\ slab_state' = [slab_state EXCEPT ![Page(p_idx)] = 1]
    /\ p_pc' = "poll_ring"
    /\ UNCHANGED <<slab_data, ring_seq, ring_desc, p_idx, c_idx, c_pc, c_page, c_val, delivered>>

PrefillPollRing ==
    /\ p_pc = "poll_ring"
    /\ ring_seq[Slot(p_idx)] = 2 * Lap(p_idx)
    /\ p_pc' = "write_ring"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, ring_desc, p_idx, c_idx, c_pc, c_page, c_val, delivered>>

PrefillWriteRing ==
    /\ p_pc = "write_ring"
    /\ ring_desc' = [ring_desc EXCEPT ![Slot(p_idx)] = Page(p_idx)]
    /\ p_pc' = "publish_ring"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, p_idx, c_idx, c_pc, c_page, c_val, delivered>>

PrefillPublishRing ==
    /\ p_pc = "publish_ring"
    /\ ring_seq' = [ring_seq EXCEPT ![Slot(p_idx)] = 2 * Lap(p_idx) + 1]
    /\ p_idx' = p_idx + 1
    /\ p_pc' = "wait_slab"
    /\ UNCHANGED <<slab_state, slab_data, ring_desc, c_idx, c_pc, c_page, c_val, delivered>>

\* --- Decode Worker (Consumer) ---
DecodePollRing ==
    /\ c_pc = "poll_ring"
    /\ c_idx < MaxPages
    /\ ring_seq[Slot(c_idx)] = 2 * Lap(c_idx) + 1
    /\ c_pc' = "read_ring"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, ring_desc, p_idx, p_pc, c_idx, c_page, c_val, delivered>>

DecodeReadRing ==
    /\ c_pc = "read_ring"
    /\ c_page' = ring_desc[Slot(c_idx)]
    /\ c_pc' = "release_ring"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, ring_desc, p_idx, p_pc, c_idx, c_val, delivered>>

DecodeReleaseRing ==
    /\ c_pc = "release_ring"
    /\ ring_seq' = [ring_seq EXCEPT ![Slot(c_idx)] = 2 * (Lap(c_idx) + 1)]
    /\ c_pc' = "read_slab"
    /\ UNCHANGED <<slab_state, slab_data, ring_desc, p_idx, p_pc, c_idx, c_page, c_val, delivered>>

DecodeReadSlab ==
    /\ c_pc = "read_slab"
    /\ c_val' = slab_data[c_page]
    /\ c_pc' = "release_slab"
    /\ UNCHANGED <<slab_state, slab_data, ring_seq, ring_desc, p_idx, p_pc, c_idx, c_page, delivered>>

DecodeReleaseSlab ==
    /\ c_pc = "release_slab"
    /\ slab_state' = [slab_state EXCEPT ![c_page] = 0]
    /\ delivered' = Append(delivered, c_val)
    /\ c_idx' = c_idx + 1
    /\ c_pc' = "poll_ring"
    /\ UNCHANGED <<slab_data, ring_seq, ring_desc, p_idx, p_pc, c_page, c_val>>

Next ==
    \/ PrefillWaitSlab \/ PrefillWriteSlab \/ PrefillMarkSlab
    \/ PrefillPollRing \/ PrefillWriteRing \/ PrefillPublishRing
    \/ DecodePollRing  \/ DecodeReadRing   \/ DecodeReleaseRing
    \/ DecodeReadSlab  \/ DecodeReleaseSlab

\* --- Safety Invariants ---
NoSlabDataRace ==
    ~(/\ p_pc \in {"write_slab", "mark_slab"}
      /\ c_pc \in {"read_slab", "release_slab"}
      /\ Page(p_idx) = c_page)

NoRingDataRace ==
    ~(/\ p_pc \in {"write_ring", "publish_ring"}
      /\ c_pc \in {"read_ring", "release_ring"}
      /\ Slot(p_idx) = Slot(c_idx))

ExactKVDelivery ==
    \A k \in 1..Len(delivered) : delivered[k] = k

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
=============================================================================
