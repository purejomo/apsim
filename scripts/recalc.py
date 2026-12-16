# 서빙 기록(APSIM_LOG)의 단계들을 GPU·vLLM 없이 풀 시간 모델에 다시 넣는다.
#   python3 scripts/recalc.py results/pool_steps.jsonl                      설정 그대로: 기록된 시간과 같아야 함
#   python3 scripts/recalc.py results/pool_steps.jsonl mode=pipelined compute=4e12 full_exchange=true
# 기록의 카드별 일(work)을 그대로 쓰므로, 카드 배치나 읽기 양을 바꾸는 키는 바꿀 수 없다 (다시 서빙해야 함).
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from apsim.pool import AttentionPool, LayerWork, PoolHW  # noqa: E402

FIXED = {"nodes", "cards_per_node", "reach", "wiring", "stride", "adjacency", "stripe_pages", "batch_share"}


def value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text                                   # 따옴표 없는 문자열 (예: mode=pipelined)


def main(path, sets):
    lines = [json.loads(line) for line in open(path) if line.strip()]
    head = next((line for line in lines if "config" in line), None)
    if head is None:
        sys.exit(f"{path}: no config line (log written by an older apsim?)")
    cfg = dict(head["config"], port_split=tuple(head["config"]["port_split"]))
    over = {k: value(v) for k, v in (s.split("=", 1) for s in sets)}
    if FIXED & over.keys():
        sys.exit(f"cannot change {sorted(FIXED & over.keys())}: they change placement or the recorded work")
    pool = AttentionPool(PoolHW(**cfg), node=head["node"])
    pool.configure(**over)

    steps = [line for line in lines if "work" in line]
    old, new = {}, {}
    for line in steps:
        w = LayerWork(**{k: np.array(v) if isinstance(v, list) else v for k, v in line["work"].items()})
        for k, v in pool.time(w).items():
            new[k] = new.get(k, 0.0) + v * line["layers"] * 1e3
        for k, v in line["step_ms"].items():
            old[k] = old.get(k, 0.0) + v
    print(f"{len(steps)} steps, overrides {over or 'none'}   (ms, all steps)")
    for k in new:
        print(f"  {k:10s} recorded {old.get(k, 0.0):12.4f}   recalculated {new[k]:12.4f}")
    return old, new


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__ or "usage: recalc.py LOG [key=value ...]")
    main(sys.argv[1], sys.argv[2:])
