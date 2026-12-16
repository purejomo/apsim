# apsim

apsim simulates a V80 attention pool on top of vLLM serving. In that design, GPU nodes (8x H100) keep their KV cache in a pool of V80 cards shared by many nodes, and attention is computed on the cards that hold the KV. There is no V80 hardware here: apsim computes attention for real, so outputs match stock vLLM bit for bit, and estimates the pool-side time with a model from the paper "Modeling Switchless KV Cache Pools".

It is for people studying this design with real request traffic: how batches split between GPU and pool, how long the pool side takes per step, and how that changes with wiring, card count and hardware numbers.

## Quick start

Needs an NVIDIA GPU, Python 3.11–3.14, and the model in the Hugging Face cache. Tested with vLLM 0.35.0. Docker setups: [docs/usage.md](docs/usage.md#setup).

```bash
git clone https://github.com/ketiswp/apsim.git && cd apsim
python3 -m venv .venv && . .venv/bin/activate
pip install vllm==0.35.0 -e .
export VLLM_USE_FLASHINFER_SAMPLER=0      # avoids a FlashInfer build error with an older system CUDA

# terminal 1: serve with the pool simulation on
APSIM_POLICY=pool-home APSIM_POOL=configs/pool.json APSIM_LOG=results/pool_steps.jsonl \
  vllm serve Qwen/Qwen3-0.6B --attention-backend CUSTOM \
  --gpu-memory-utilization 0.4 --kv-cache-memory-bytes 4294967296 --max-model-len 8192

# terminal 2: send a request, then read the per-step pool time
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":8}'
tail -n 3 results/pool_steps.jsonl
```

## What you get

- **Unchanged answers.** Requests served through the pool return the same tokens as stock vLLM. `tests/test_equivalence.py` checks this.
- **A per-step pool time log.** Each step records how many requests went where (GPU, pool, or fetched from the pool), and the pool-side time split into card read, PCIe exchange, QSFP relay, fetch and write-back.
- **What-if runs without a GPU.** `scripts/recalc.py` recomputes a recorded log with other hardware numbers or timing modes. `scripts/paper_check.py` reproduces the paper's numbers.
- **Configurable pool.** Node count, cards reached, wiring (the paper's and switchless's, or your own), hardware numbers, and timing options, all in one JSON file.

## Settings and caveats

- apsim turns on only with `--attention-backend CUSTOM`. `APSIM_POLICY=gpu-only` (the default) behaves like stock vLLM.
- Pool settings live in `configs/pool.json`. Keys left out take the paper's values. All keys and environment variables: [configs/README.md](configs/README.md).
- Options that go beyond the paper's model (`mode: pipelined`, `batch_share`, `full_exchange`) are off by default. With them on, times differ from the paper on purpose.
- The pool's KV store takes as much GPU memory as the KV cache, so size it with `--kv-cache-memory-bytes`.
- vLLM logs warm-up steps too. Clear the log (`: > results/pool_steps.jsonl`) once the server is up.
- Known limits (capacity only warned about, TP, wiring bandwidth, one pool per engine): [apsim/README.md](apsim/README.md#limitations).

## Where to look

| To | Read |
|---|---|
| Install with Docker, run a full serving session, read the log, run the checks | [docs/usage.md](docs/usage.md) |
| Look up a setting or an environment variable | [configs/README.md](configs/README.md) |
| See how requests are routed, how time is computed, and the limits | [apsim/README.md](apsim/README.md) |
| Read the design rationale and open questions | [docs/design.md](docs/design.md) |

## License

Apache License 2.0. See [LICENSE](LICENSE).
