# 어텐션 풀 가지의 출력이 vLLM FlashAttention과 같은지, 그리고 풀 쪽 시간이 나오는지.
#   python3 tests/test_equivalence.py      (컨테이너 안에서)
# pool-home 은 APSIM_POISON=1: GPU KV 캐시를 단계마다 NaN으로 덮어, 풀에서 가져오지 않고 읽으면 출력이 망가진다.
# 풀로 보낼 새 토큰 한계 8, 한 단계 64토큰 -> G(처음 보는 프롬프트), F(캐시 적중·나뉜 prefill), P(decode) 가 모두 나온다.
import json
import os
import subprocess
import sys
from collections import Counter

MODEL = "Qwen/Qwen3-0.6B"
SHARED = "You are a helpful assistant. Answer briefly and precisely. " * 20     # 공유 앞부분 (prefix cache)
PROMPTS = [
    "The capital of France is",
    SHARED + "Q: What is 17 * 23?\nA:",
    SHARED + "Q: Name three primary colors.\nA:",
    "def fibonacci(n):\n",
] * 4
ENGINE = dict(gpu_memory_utilization=0.4, max_model_len=4096, kv_cache_memory_bytes=2 << 30,   # 풀 저장소가 KV만큼 더 씀
              max_num_batched_tokens=64, max_num_seqs=16,
              compilation_config={"cudagraph_mode": "PIECEWISE"})   # apsim은 어텐션을 graph 밖에서 돌림 -> 기준도 같은 모드


def child(backend):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"      # 워커가 이 프로세스 안 -> pool 기록이 보임
    from vllm import LLM, SamplingParams
    from apsim.pool import pool
    pool.configure(nodes=4, reach=8, wiring="ring")
    pool.node = 1
    llm = LLM(MODEL, attention_backend=backend, **ENGINE)
    pool.log.clear()
    outs = llm.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=32))
    modes, time = Counter(), Counter()
    for e in pool.log:
        modes.update(e["modes"])
        for k, v in e["time"].items():
            time[k] += v * e["layers"]                        # 한 층 시간 x 풀 층 수 = 단계의 풀 쪽 시간
    used = sorted(set(pool.card_of(__import__("numpy").arange(len(pool.page_card)))) - {-1})
    print("RESULT " + json.dumps({"tokens": [o.outputs[0].token_ids for o in outs], "steps": len(pool.log),
                                  "modes": modes, "time_ms": {k: round(v * 1e3, 3) for k, v in time.items()},
                                  "cards": [int(c) for c in used]}))


def run(backend, **env):
    out = subprocess.run([sys.executable, __file__, backend], capture_output=True, text=True, env={**os.environ, **env})
    line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT ")), None)
    if line is None:
        sys.exit(f"{backend} {env} failed:\n{out.stderr[-4000:]}")
    return json.loads(line[7:])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1])
        sys.exit()
    base = run("FLASH_ATTN")
    assert base["steps"] == 0, "FLASH_ATTN run must not touch the pool"
    for name, env in [("gpu-only", {"APSIM_POLICY": "gpu-only"}),
                      ("pool-home", {"APSIM_POLICY": "pool-home", "APSIM_POOL_MAX_NEW": "8", "APSIM_POISON": "1"})]:
        ours = run("CUSTOM", **env)
        same = sum(a == b for a, b in zip(base["tokens"], ours["tokens"]))
        print(f"{name:9s} same={same}/{len(PROMPTS)} steps={ours['steps']} modes={ours['modes']}")
        print(f"          cards={ours['cards']}")
        print(f"          pool time (ms, all steps) = {ours['time_ms']}")
        assert same == len(PROMPTS)
        if name == "pool-home":
            assert all(ours["modes"].get(m, 0) > 0 for m in "GPF"), ours["modes"]
    print("PASS")
