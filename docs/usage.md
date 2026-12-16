# Using apsim

Setup options, a full serving session, the log format, and the checks. Settings are listed in [../configs/README.md](../configs/README.md).

## Setup

apsim is a vLLM plugin installed with `pip install -e .`, so it runs wherever vLLM runs. It builds on vLLM's FlashAttention backend internals and is tested with **vLLM 0.35.0**. Other versions may need changes. Models are read from the Hugging Face cache (`~/.cache/huggingface`).

### Option A: dev container (Docker Compose)

Needs Docker with the NVIDIA container runtime.

```bash
docker compose -f docker/compose.yaml up -d --build
```

- Each build pulls the latest `vllm/vllm-openai:latest` and installs apsim.
- The project folder is mounted at `/workspace/apsim`, so code changes take effect without a rebuild. Rebuild only after changing `pyproject.toml`.
- The container only idles and publishes no ports. Run commands in it with `docker compose -f docker/compose.yaml exec apsim ...`, and pass environment variables with `-e NAME=value`.

### Option B: another vLLM container

```bash
docker run --rm -it --gpus all --ipc host --entrypoint bash \
  -v "$PWD":/workspace/apsim -v ~/.cache/huggingface:/root/.cache/huggingface \
  -w /workspace/apsim vllm/vllm-openai:latest
pip install --no-deps -e .      # inside the container
```

### Option C: without Docker

This is the README's quick start. It needs an NVIDIA driver that supports the CUDA version of the vLLM wheel.

```bash
python3 -m venv .venv && . .venv/bin/activate      # or: uv venv -p 3.12 .venv
pip install vllm==0.35.0 -e .
export VLLM_USE_FLASHINFER_SAMPLER=0
```

On first use, FlashInfer compiles its sampling kernel with the system `nvcc`. If the system CUDA toolkit is older than the one PyTorch was built for (for example CUDA 12.4 against a CUDA 13 wheel), the build fails with `nvcc fatal: Unknown option '--compress-mode=size'`. `VLLM_USE_FLASHINFER_SAMPLER=0` uses vLLM's own sampler instead. Installing a matching CUDA toolkit also works.

The commands below are written for Option C, run from the repository root. With Docker, put `docker compose -f docker/compose.yaml exec apsim` in front of them, and use `/workspace/apsim/...` paths.

## A serving session

1. **Settings.** Edit `configs/pool.json` (see [../configs/README.md](../configs/README.md)).
2. **Start the server** (terminal 1):
   ```bash
   APSIM_POLICY=pool-home APSIM_POOL=configs/pool.json APSIM_LOG=results/pool_steps.jsonl \
     vllm serve Qwen/Qwen3-0.6B --attention-backend CUSTOM \
     --gpu-memory-utilization 0.4 --kv-cache-memory-bytes 4294967296 --max-model-len 8192
   ```
   Once `curl localhost:8000/health` answers, clear the warm-up steps: `: > results/pool_steps.jsonl`.
3. **Send requests** (terminal 2). One request:
   ```bash
   curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
     -d '{"model":"Qwen/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":8}'
   ```
   Load with a fixed number of concurrent requests:
   ```bash
   vllm bench serve --model Qwen/Qwen3-0.6B --dataset-name random \
     --random-input-len 512 --random-output-len 64 --num-prompts 32 --max-concurrency 8
   ```
   The TTFT, TPOT and throughput it reports are measured on the local GPU. They are not corrected for the pool time.
4. **Read the log**: `tail -f results/pool_steps.jsonl` (format below).
5. **Stop**: Ctrl+C in terminal 1, or `pkill -f "vllm serve"`. After changing settings, start again from step 2.

## Log format

The first line is `{"config": {...}, "node": ...}`, the settings in use. It is written again whenever the file is empty, for example after clearing it. Then there is one line per step. With TP > 1, only rank 0 writes.

| Key | Meaning |
|---|---|
| `ts` | time the step was built (Unix seconds) |
| `node` | this engine's node id |
| `modes` | requests per mode `{"G", "P", "F", "S"}` (see [../apsim/README.md](../apsim/README.md)) |
| `query_tokens` | query tokens sent to the pool |
| `layers` | number of pooled layers |
| `layer_us` | pool-side time of one layer (µs): `read`, `exchange`, `relay`, `fetch`, `write_back`, `total` |
| `step_ms` | the same over all pooled layers (ms) |
| `max_card_gib` | KV on the fullest card over all pooled layers. This is an upper bound (freed blocks are not seen). Above `hbm_capacity`, a warning is printed |
| `work` | per-card work of one layer, the input of the timing model, used by `scripts/recalc.py` |

## Recompute a log without a GPU

```bash
python3 scripts/recalc.py results/pool_steps.jsonl                          # same settings: same times
python3 scripts/recalc.py results/pool_steps.jsonl mode=pipelined compute=4e12 full_exchange=true
```

Hardware numbers and timing options can be changed. Keys that change card placement or the recorded work (`nodes`, `reach`, `wiring`, `stride`, `adjacency`, `stripe_pages`, `batch_share`) need a new serving run, and recalc refuses them.

## Checks

```bash
# Paper numbers with default settings (no vLLM, under a second): 36 values, OK / DIFF
python3 scripts/paper_check.py

# Outputs match stock vLLM (a few minutes, GPU): stock FlashAttention vs gpu-only vs pool-home, NaN check on, PASS
python3 tests/test_equivalence.py

# Timing pieces, no GPU: shared reads, sum/pipelined, full_exchange, wirings, settings checks, log -> recalc
for t in test_read_tokens test_time_mode test_wiring_log; do PYTHONPATH=. python3 tests/$t.py; done
```

`paper_check.py` checks the default (paper) model only. With `mode: pipelined`, `batch_share` or `full_exchange`, different numbers are expected.
