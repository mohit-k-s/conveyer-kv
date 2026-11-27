#!/usr/bin/env python3
"""
Real-Model Disaggregated Serving Benchmark on 2x H100 SXM (NV18):
  Model: Qwen/Qwen2.5-7B-Instruct (bfloat16)
  Prefill PID (GPU 0) -> Decode PID (GPU 1)
  Compares:
    1. Conveyor-KV (ConveyorRing<KVPageDescriptor> + CUDA IPC over NV18 NVLink)
    2. Host-Staged Copy Baseline (GPU 0 -> CPU RAM -> multiprocessing.Queue -> GPU 1)
  Verifies 100% token-for-token identical generated text.
"""
import ctypes
import multiprocessing as mp
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SHM_NAME = "/conveyor_kv_qwen_shm"
LIB_PATH = "/root/conveyor-kv/libconveyor_kv_ipc.so"


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.ckv_create_shm.argtypes = [ctypes.c_char_p]
    lib.ckv_create_shm.restype = ctypes.c_void_p
    lib.ckv_open_shm.argtypes = [ctypes.c_char_p]
    lib.ckv_open_shm.restype = ctypes.c_void_p
    lib.ckv_close_shm.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.ckv_export_gpu_slab.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ckv_import_gpu_slab.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ckv_import_gpu_slab.restype = ctypes.c_void_p
    lib.ckv_release_gpu_slab.argtypes = [ctypes.c_void_p]
    lib.ckv_push_desc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.ckv_pop_desc.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    return lib


def build_prompt(tokenizer, target_tokens=4096):
    # Realistic long-context systems prompt
    base = (
        "You are an expert AI systems engineer. Below is a system telemetry log.\n"
        + ("LOG: node=h100-01 kv_pages=16384 latency_us=74.4 status=OK\n" * 300)
        + "\nQuestion: In one concise sentence, why does zero-copy CUDA IPC over NVLink beat host-staged KV-cache copies?\nAnswer:"
    )
    ids = tokenizer(base, return_tensors="pt").input_ids
    if ids.shape[1] > target_tokens:
        # Keep the question at the end
        q_ids = tokenizer("\nQuestion: In one concise sentence, why does zero-copy CUDA IPC over NVLink beat host-staged KV-cache copies?\nAnswer:", return_tensors="pt").input_ids
        ids = torch.cat([ids[:, : target_tokens - q_ids.shape[1]], q_ids], dim=1)
    return ids


def decode_worker(ready_ev, start_ev, host_q, result_q, seq_len, num_layers, num_kv_heads, head_dim):
    torch.cuda.set_device(1)
    lib = load_lib()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda:1").eval()

    # Wait for Prefill to create shm & export GPU 0 slab
    ready_ev.wait()
    shm = lib.ckv_open_shm(SHM_NAME.encode())
    remote_ptr = lib.ckv_import_gpu_slab(shm, 1)

    # Local GPU 1 receive slab (same shape as GPU 0 slab)
    kv_shape = (num_layers, 2, 1, num_kv_heads, seq_len, head_dim)
    slab_elems = num_layers * 2 * num_kv_heads * seq_len * head_dim
    slab_bytes = slab_elems * 2  # bfloat16
    local_kv_gpu1 = torch.empty(kv_shape, dtype=torch.bfloat16, device="cuda:1")

    # Warmup GPU 1 decode kernel
    dummy = torch.tensor([[1]], device="cuda:1")
    with torch.no_grad():
        _ = model(dummy)
    torch.cuda.synchronize(1)

    # Signal Prefill we are ready for Path 1: Conveyor-KV (ConveyorRing + CUDA IPC NVLink)
    start_ev.set()

    req_id = ctypes.c_uint64(0)
    layer_idx = ctypes.c_uint32(0)
    first_tok_id = ctypes.c_uint32(0)
    ntok = ctypes.c_uint32(0)

    # Wait for ConveyorRing handoff descriptor
    lib.ckv_pop_desc(shm, ctypes.byref(req_id), ctypes.byref(layer_idx), ctypes.byref(first_tok_id), ctypes.byref(ntok))
    t0 = time.perf_counter()

    # Zero-host-copy NV18 NVLink P2P pull directly from GPU 0 VRAM -> GPU 1 VRAM
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    # cudaMemcpyDeviceToDevice = 3
    rc = cudart.cudaMemcpy(ctypes.c_void_p(local_kv_gpu1.data_ptr()), ctypes.c_void_p(remote_ptr), slab_bytes, 3)
    assert rc == 0, f"cudaMemcpy D2D failed: {rc}"
    torch.cuda.synchronize(1)
    t_handoff = (time.perf_counter() - t0) * 1000.0

    # Build DynamicCache and generate real tokens on GPU 1
    cache = DynamicCache()
    for l in range(num_layers):
        cache.update(local_kv_gpu1[l, 0], local_kv_gpu1[l, 1], l)

    next_tok = torch.tensor([[first_tok_id.value]], device="cuda:1", dtype=torch.long)
    gen_tokens_ckv = [first_tok_id.value]
    with torch.no_grad():
        out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
        tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        torch.cuda.synchronize(1)
        t_first_tok = (time.perf_counter() - t0) * 1000.0
        gen_tokens_ckv.append(tok)
        for _ in range(24):
            out = model(input_ids=torch.tensor([[tok]], device="cuda:1"), past_key_values=out.past_key_values, use_cache=True)
            tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
            gen_tokens_ckv.append(tok)

    text_ckv = tokenizer.decode(gen_tokens_ckv, skip_special_tokens=True)

    # --- Path 2: Host-Staged Copy Baseline (CPU RAM + Queue -> GPU 1) ---
    t_h0 = time.perf_counter()
    cpu_kv, first_tok_host = host_q.get()
    gpu1_kv_host = cpu_kv.to("cuda:1", non_blocking=False)
    torch.cuda.synchronize(1)
    t_host_handoff = (time.perf_counter() - t_h0) * 1000.0

    cache2 = DynamicCache()
    for l in range(num_layers):
        cache2.update(gpu1_kv_host[l, 0], gpu1_kv_host[l, 1], l)

    gen_tokens_host = [first_tok_host]
    with torch.no_grad():
        out2 = model(input_ids=torch.tensor([[first_tok_host]], device="cuda:1"), past_key_values=cache2, use_cache=True)
        tok2 = int(out2.logits[:, -1, :].argmax(dim=-1).item())
        torch.cuda.synchronize(1)
        t_host_first_tok = (time.perf_counter() - t_h0) * 1000.0
        gen_tokens_host.append(tok2)
        for _ in range(24):
            out2 = model(input_ids=torch.tensor([[tok2]], device="cuda:1"), past_key_values=out2.past_key_values, use_cache=True)
            tok2 = int(out2.logits[:, -1, :].argmax(dim=-1).item())
            gen_tokens_host.append(tok2)

    lib.ckv_release_gpu_slab(remote_ptr)
    lib.ckv_close_shm(shm, None, 0)

    result_q.put({
        "ckv_handoff_ms": t_handoff,
        "ckv_ttft_ms": t_first_tok,
        "host_handoff_ms": t_host_handoff,
        "host_ttft_ms": t_host_first_tok,
        "exact_match": (gen_tokens_ckv == gen_tokens_host),
        "text": text_ckv,
        "kv_mb": slab_bytes / (1024 * 1024),
    })


def main():
    mp.set_start_method("spawn")
    torch.cuda.set_device(0)
    lib = load_lib()

    print(f"Loading {MODEL_ID} on GPU 0 (Prefill) and GPU 1 (Decode)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda:0").eval()

    input_ids = build_prompt(tokenizer, target_tokens=4096).to("cuda:0")
    seq_len = input_ids.shape[1]
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads

    # Run real Prefill on GPU 0
    with torch.no_grad():
        prefill_out = model(input_ids=input_ids, use_cache=True)
    torch.cuda.synchronize(0)
    first_tok = int(prefill_out.logits[:, -1, :].argmax(dim=-1).item())

    # Pack real KV-cache into contiguous GPU 0 slab
    kv_slab = torch.empty((num_layers, 2, 1, num_kv_heads, seq_len, head_dim), dtype=torch.bfloat16, device="cuda:0")
    for l in range(num_layers):
        kv_slab[l, 0].copy_(prefill_out.past_key_values[l][0])
        kv_slab[l, 1].copy_(prefill_out.past_key_values[l][1])
    torch.cuda.synchronize(0)

    shm = lib.ckv_create_shm(SHM_NAME.encode())
    lib.ckv_export_gpu_slab(shm, ctypes.c_void_p(kv_slab.data_ptr()), kv_slab.numel() * 2, 0)

    ready_ev = mp.Event()
    start_ev = mp.Event()
    host_q = mp.Queue()
    result_q = mp.Queue()

    p = mp.Process(
        target=decode_worker,
        args=(ready_ev, start_ev, host_q, result_q, seq_len, num_layers, num_kv_heads, head_dim),
    )
    p.start()
    ready_ev.set()
    start_ev.wait()

    # Path 1: Push descriptor over ConveyorRing (zero host copy)
    lib.ckv_push_desc(shm, 1, num_layers, first_tok, seq_len)

    # Path 2: Host-staged baseline (copy KV to CPU RAM & send via Queue)
    time.sleep(0.2)
    cpu_kv = kv_slab.to("cpu")
    host_q.put((cpu_kv, first_tok))

    res = result_q.get()
    p.join()
    lib.ckv_close_shm(shm, SHM_NAME.encode(), 1)

    print("\n========================================================================")
    print(f" REAL MODEL: {MODEL_ID} | Prompt: {seq_len} tokens | KV: {res['kv_mb']:.1f} MiB")
    print("========================================================================")
    print(f"| Path (GPU 0 Prefill -> GPU 1 Decode) | KV Handoff | E2E Decode TTFT | Speedup | Tokens Match |")
    print(f"| :--- | :---: | :---: | :---: | :---: |")
    print(f"| **Conveyor-KV (ConveyorRing + CUDA IPC NV18)** | **{res['ckv_handoff_ms']:.2f} ms** | **{res['ckv_ttft_ms']:.2f} ms** | **{res['host_handoff_ms']/res['ckv_handoff_ms']:.1f}x** (handoff) | **{res['exact_match']}** |")
    print(f"| **Host-Staged Copy (CPU RAM + Queue)** | {res['host_handoff_ms']:.2f} ms | {res['host_ttft_ms']:.2f} ms | 1.0x | {res['exact_match']} |")
    print(f"\nGenerated output (GPU 1): {res['text']!r}\n")


if __name__ == "__main__":
    main()
