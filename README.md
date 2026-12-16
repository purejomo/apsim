# apsim

A vLLM plugin that simulates a V80 attention pool.
The KV cache of GPU nodes (8x H100) is kept in a pool of V80 cards shared by many nodes, and attention is computed on the cards that hold the KV. apsim runs this design on top of vLLM serving.

- **Functional**: attention for requests sent to the pool gives the same bits as stock vLLM. The pool has its own KV store and places the KV on cards page by page.
- **Timing**: for every step, apsim computes the pool-side time (card HBM read, PCIe exchange, QSFP relay, fetch to GPU, write-back) and writes it to a log file.
- The model and its numbers follow the paper "Modeling Switchless KV Cache Pools" (Section II, Table I). Design notes: [docs/design.md](docs/design.md).

## Layout

```
apsim/
├── apsim/
│   ├── __init__.py            # vLLM plugin registration (enabled with --attention-backend CUSTOM)
│   ├── backend.py             # splits each batch of vLLM's FlashAttention backend into a GPU path and a pool path
│   ├── routing.py             # picks how each request is handled (G/P/F)
│   └── pool.py                # pool simulator: card placement, wiring (hop counts), timing model, pool KV store
├── configs/
│   └── pool.json              # pool settings (hardware, wiring, node id)
├── scripts/
│   └── paper_check.py         # recomputes the paper's numbers with the simulator and compares
├── tests/
│   └── test_equivalence.py    # checks that outputs match stock vLLM
├── docker/
│   └── compose.yaml           # dev container (latest vllm/vllm-openai image + apsim installed)
├── docs/
│   └── design.md              # design notes
└── results/                   # per-step logs written while serving (not tracked)
```

### How a request is handled

| Mode | KV lives on | Computed on | When |
|---|---|---|---|
| G | GPU | GPU | large prefill of an unseen prompt; new KV is written back to the pool |
| P | pool | pool | decode, or requests whose new tokens are at most the limit |
| F | pool → GPU | GPU | prefix KV is in the pool and there are many new tokens; prefix pages are fetched from the pool |

## Setup

apsim is a vLLM plugin installed with `pip install -e .`; it runs wherever vLLM runs.
It builds on vLLM's FlashAttention backend internals and is tested with **vLLM 0.35.0**; other versions may need changes.
Models are read from the Hugging Face cache (`~/.cache/huggingface`).

```bash
git clone https://github.com/ketiswp/apsim.git
cd apsim
```

### Option A: dev container (Docker Compose)

Needs Docker with the NVIDIA container runtime.

```bash
docker compose -f docker/compose.yaml up -d --build
```

- Each build pulls the latest `vllm/vllm-openai:latest` and installs apsim.
- The project folder is mounted at `/workspace/apsim` in the container, so code changes take effect without a rebuild (rebuild only after changing `pyproject.toml`).
- The container only idles and publishes no ports. Run commands inside it with `docker compose -f docker/compose.yaml exec apsim ...`.

### Option B: another vLLM container

In any container that already has vLLM, mount or copy the repository and install it:

```bash
docker run --rm -it --gpus all --ipc host --entrypoint bash \
  -v "$PWD":/workspace/apsim -v ~/.cache/huggingface:/root/.cache/huggingface \
  -w /workspace/apsim vllm/vllm-openai:latest
pip install --no-deps -e .      # inside the container
```

### Option C: without Docker

Needs Python 3.11–3.14 and an NVIDIA driver that supports the CUDA version of the vLLM wheel.

```bash
python3 -m venv .venv && . .venv/bin/activate      # or: uv venv -p 3.12 .venv
pip install vllm==0.35.0 -e .
export VLLM_USE_FLASHINFER_SAMPLER=0               # see below
```

On first use FlashInfer compiles its sampling kernel with the system `nvcc`. If the system CUDA toolkit is older than the one PyTorch was built for (e.g. CUDA 12.4 against a CUDA 13 wheel), the build fails with `nvcc fatal: Unknown option '--compress-mode=size'`. `VLLM_USE_FLASHINFER_SAMPLER=0` uses vLLM's own sampler instead; installing a matching CUDA toolkit also works.

### Running the commands below

The commands in the following sections are written for Option A.
With Option B or C, run the part after `docker compose -f docker/compose.yaml exec apsim` from the repository root, and pass environment variables with `export` (or before the command) instead of `-e`.

## Serving with the simulation

### 1. Pool settings

Edit [configs/pool.json](configs/pool.json). Keys left out use the defaults from the paper's Table I.

| Key | Meaning | Default |
|---|---|---|
| `node` | id of this engine's GPU node | 0 |
| `nodes` | number of nodes in the pool | 16 |
| `reach` | number of cards this node reaches (N) | 32 |
| `port_split` | split of a card's 4 ports into [same node, other nodes] | [1, 3] |
| `wiring` | `linear`, `ring`, `ring+shortcut`, `ring+cross`, `one-hop` | `ring+cross` |
| `stride` | nodes skipped by `ring+shortcut` and `ring+cross` | 6 |
| `stripe_pages` | consecutive pages placed on one card | 1 |
| `hop_cost` | one-way cost of one hop, c (s) | 0.5e-6 |
| `hbm_bw`, `compute` | card HBM read (B/s), card compute (FLOP/s) | 742e9, 10e12 |
| `qsfp_bw`, `pcie_bw`, `pcie_query_bw`, `pcie_rtt` | QSFP, PCIe (bulk), PCIe (one query), PCIe round trip | 21.6e9, 50.1e9, 7.4e9, 22e-6 |
| `send_new_kv` | also count the new tokens' K and V in the PCIe exchange (the paper does not) | false |

### 2. Start the server (terminal 1)

```bash
docker compose -f docker/compose.yaml exec \
  -e APSIM_POLICY=pool-home \
  -e APSIM_POOL=/workspace/apsim/configs/pool.json \
  -e APSIM_LOG=/workspace/apsim/results/pool_steps.jsonl \
  apsim vllm serve Qwen/Qwen3-0.6B --attention-backend CUSTOM \
    --gpu-memory-utilization 0.4 --kv-cache-memory-bytes 4294967296 --max-model-len 8192
```

| Variable | Meaning |
|---|---|
| `APSIM_POLICY` | `pool-home` (use the pool) or `gpu-only` (same as stock vLLM, default) |
| `APSIM_POOL_MAX_NEW` | most new tokens a request may have to go to the pool (default 128); above it, G or F |
| `APSIM_POOL` | pool settings: path to a JSON file, or a JSON string |
| `APSIM_LOG` | JSONL file for the per-step log (no log if unset) |
| `APSIM_POISON` | `1` fills the GPU KV with NaN after every step to check the pool path (slow, for testing) |

- apsim is enabled only with `--attention-backend CUSTOM`.
- The pool store takes as much GPU memory as the KV cache, so set the KV size with `--kv-cache-memory-bytes`.
- Once the server is up (`curl localhost:8000/health` answers), clear the log before sending requests, since the warm-up steps vLLM runs at startup are logged too: `: > results/pool_steps.jsonl`

### 3. Send requests (terminal 2)

One request:

```bash
docker compose -f docker/compose.yaml exec apsim curl -s localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":8}'
```

Load with a fixed number of concurrent requests:

```bash
docker compose -f docker/compose.yaml exec apsim vllm bench serve --model Qwen/Qwen3-0.6B \
  --dataset-name random --random-input-len 512 --random-output-len 64 \
  --num-prompts 32 --max-concurrency 8
```

The TTFT, TPOT and throughput it reports are measured on the local GPU, not corrected for the pool time.

### 4. Read the log (host)

```bash
tail -f results/pool_steps.jsonl
```

One line per step:

| Key | Meaning |
|---|---|
| `ts` | time the step was built (Unix seconds) |
| `node` | this engine's node id |
| `modes` | requests per mode `{"G", "P", "F", "S"}` |
| `query_tokens` | query tokens sent to the pool |
| `layers` | number of pooled layers |
| `layer_us` | pool-side time of one layer (µs): `read`, `exchange`, `relay`, `fetch`, `write_back`, `total` |
| `step_ms` | the same over all pooled layers (ms) |

### 5. Stop, change settings

Press Ctrl+C in terminal 1, or from another terminal:

```bash
docker compose -f docker/compose.yaml exec apsim pkill -f "vllm serve"
```

After changing settings, start again from step 2.

## Checks

```bash
# Paper numbers (no vLLM, under a second): compares 36 values from the paper, OK / DIFF
docker compose -f docker/compose.yaml exec apsim python3 scripts/paper_check.py

# Outputs match stock vLLM (1-2 min): stock FlashAttention vs gpu-only vs pool-home (NaN check on), PASS
docker compose -f docker/compose.yaml exec apsim python3 tests/test_equivalence.py
```

## Timing model

Pool-side time of one layer in one step (`time()` in `apsim/pool.py`):

- **P (attention in the pool)**: the paper's Eq. 2–4, extended to per-card work
  - `read` = max over cards of max(KV bytes / B, operations / Φ)
  - `exchange` = r + query bytes / B_x
  - `relay` = 2 · H · c (H: hops to the farthest card used)
- **F fetch and write-back** (outside the paper's scope, an assumption): max(all bytes / (2 · PCIe), bytes from other nodes / (2 · o · Bq)) + r/2 + H · c
- The three are added (no overlap, conservative as in the paper). The GPU's own time is not included.

## Limitations

- The pool store takes as much GPU memory as the KV cache.
- vLLM still allocates GPU KV blocks for every request, so the capacity gain from the pool is not modeled yet.
- Card capacity (30 GiB) is not checked.
- One pool per engine. Several engines (models, nodes) sharing one pool, and the queuing between them, are not modeled yet.
- Supported wirings: `linear`, `ring`, `ring+shortcut`, `ring+cross`, `one-hop`. The two hypercube wirings are not implemented.
- Only plain causal decoder attention layers are pooled. Other layers (sliding window and so on) keep their KV on the GPU and run as in stock vLLM.

## License

Apache License 2.0. See [LICENSE](LICENSE).
