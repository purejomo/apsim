# apsim package

| File | Role |
|---|---|
| `__init__.py` | vLLM plugin registration (enabled with `--attention-backend CUSTOM`) |
| `backend.py` | extends vLLM's FlashAttention backend. Every step, it splits the batch into a GPU path and a pool path, places pages on cards, and builds the per-card work for the timing model |
| `routing.py` | picks how each request is handled (G/P/F) |
| `pool.py` | pool simulator: wiring (hop counts), card placement, timing model, pool KV store, step log |

## How a request is handled

| Mode | KV lives on | Computed on | When |
|---|---|---|---|
| G | GPU | GPU | large prefill of an unseen prompt. New KV is written back to the pool |
| P | pool | pool | decode, or requests with at most `APSIM_POOL_MAX_NEW` new tokens |
| F | pool → GPU | GPU | prefix KV is in the pool and there are many new tokens. Prefix pages are fetched from the pool |

S (prefix in the pool, recent part on the GPU, merged by LSE) is defined but not used yet.

Each layer, `backend.py` writes the step's new K and V back to the pool store, fetches prefix pages for F, runs G and F on the GPU KV cache and P on the pool store, using the same FlashAttention kernel, so outputs match bit for bit. With `APSIM_POISON=1`, it then fills the GPU pages with NaN.

## Timing model

`AttentionPool.time()` gives the pool-side time of one layer in one step. All pooled layers are assumed to take the same time.

- **P (attention in the pool)**: the paper's Eq. 2–4, extended to per-card work.
  - `read` = max over cards of max(KV bytes / B, operations / Φ). With `batch_share`, a block shared by several P requests in the step counts once in the bytes. Operations still count per request.
  - `exchange` = r + query bytes / B_x.
    With `full_exchange`, it is r + in + out:
    - in = max(query bytes / B_x, query bytes to other-node cards / (2 · o · Bq))
    - out = the same for result bytes (o, plus m and l per head)
    - Partial results merged on the way are not credited, so this is an upper bound.
  - `relay` = 2 · H · c, where H is the number of hops to the farthest card used.
- **F fetch and write-back** (an assumption, outside the paper's scope): max(all bytes / (2 · PCIe), bytes from other nodes / (2 · o · Bq)) + r/2 + H · c.
- `mode: sum` adds everything, as in the paper. `mode: pipelined`: P = r + relay + max(read, in, out), and the layer takes max(P, fetch, write-back).
- The GPU's own time is not included.

## Limitations

- The pool store takes as much GPU memory as the KV cache. vLLM still allocates GPU KV blocks for every request, so the pool's capacity gain is not modeled yet.
- Card capacity is only warned about (`max_card_gib` in the log), never enforced. Freed blocks are not seen, because there is no scheduler hook, so the count is an upper bound.
- Routing assumes any prefix KV is in the pool. This holds because every step's new KV is written back. It will need a check once placement can refuse a card.
- With TP > 1, every rank computes the node's whole pool work (the node's GPUs share its cards), and only rank 0 writes the log. Per-rank card pairs, as in switchless, are not modeled.
- One pool per engine. Several engines (models, nodes) sharing one pool, and the queuing between them, are not modeled yet.
- Wirings only give hop counts. Two links between the same cards (`ring_22`'s a-b) do not double bandwidth.
- Only plain causal decoder attention layers are pooled. Other layers (sliding window and so on) keep their KV on the GPU and run as in stock vLLM.
