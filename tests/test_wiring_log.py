# 배선(hop), 설정 검사, 기록 -> recalc 왕복.  python3 tests/test_wiring_log.py  (GPU 필요 없음)
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from apsim.pool import AttentionPool, LayerWork, PoolHW, card_hops  # noqa: E402
from recalc import main as recalc  # noqa: E402

# switchless 배선: 8쌍(노드)에서 (최대 hop, 16장 평균 hop) 이 switchless 검증 수치와 같다
for wiring, worst, mean in (("ring_22", 4, 2.0), ("searched_22", 3, 1.625), ("searched_13", 2, 1.375),
                            ("folded_hypercube_13", 2, 1.375)):
    h = card_hops(PoolHW(nodes=8, reach=16, wiring=wiring), 0)
    assert (h.max(), h.mean()) == (worst, mean), (wiring, h)
# 논문 배선은 그대로 (Table III 의 H)
assert [card_hops(PoolHW(wiring=w), 0).max() for w in ("linear", "ring", "ring+shortcut", "ring+cross")] == [15, 8, 4, 3]

# 사용자 배선 (모든 링크를 적음, 같은 노드 a-b 도): a0-a1, a1-b1 -> b1 은 2 hop
h = card_hops(PoolHW(nodes=2, reach=4, wiring="custom", adjacency={"0": [2], "2": [3]}), 0)
assert h.tolist() == [0, 0, 1, 2]

# 잘못된 설정은 시작할 때 멈춘다
pool = AttentionPool()
for bad in ({"cards_per_node": 4}, {"mode": "overlap"}):
    try:
        AttentionPool().configure(**bad); raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass
assert len(AttentionPool(PoolHW(nodes=8)).cards()) == 16          # 기본 reach 32 > 카드 16장: 전부 씀 (멈추지 않음)
cut = AttentionPool(PoolHW(nodes=2, reach=4, wiring="custom", adjacency={"0": [1]}))   # 노드 1 카드에 닿지 않음
try:
    cut.cards(); raise SystemExit("unreachable cards picked")
except ValueError:
    pass

# 기록 -> recalc: 설정 줄이 먼저 들어가고, 같은 설정이면 같은 시간, 바꾸면 다른 시간
with tempfile.TemporaryDirectory() as d:
    pool = AttentionPool(PoolHW(nodes=2, reach=4, wiring="ring"), log_path=os.path.join(d, "log.jsonl"))
    z = np.zeros(4)
    for q in (1, 3):
        w = LayerWork(np.array([500.0, 500, 0, 0]), np.array([1e6, 1e6, 0, 0]), q, z, np.array([0, 0, 16.0, 0]),
                      1024, 2048, 2176, np.array([q, q, 0, 0.0]))
        pool.record(w, pool.time(w), 28, {"P": 1})
    lines = [json.loads(line) for line in open(pool.log_path)]
    assert "config" in lines[0] and len(lines) == 3
    old, new = recalc(pool.log_path, [])
    assert all(abs(old[k] - new[k]) < 1e-3 for k in new), (old, new)
    _, slow = recalc(pool.log_path, ["hbm_bw=100e9"])
    assert slow["read"] > new["read"]
    try:
        recalc(pool.log_path, ["reach=2"]); raise SystemExit("placement key accepted")
    except SystemExit as e:
        assert "cannot change" in str(e)
print("ok")
