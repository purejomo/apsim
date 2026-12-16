# 논문 "Modeling Switchless KV Cache Pools" 의 수치를 apsim 풀 시뮬레이터(pool.place, pool.time)로 다시 내 보고 비교한다.
#   python3 scripts/paper_check.py      (vLLM 없이 돈다)
# 모델: Hy3-preview (L=80, b=4,096 B, m_q=16 KiB, F=8), 앞부분 128K, 질의는 한 번에 요청 하나 (논문 가정).
# 페이지 64토큰을 배선에서 가까운 순서의 카드에 번갈아 놓는다 -> 카드마다 같은 양 (논문의 uniform token split).
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from apsim.pool import AttentionPool, LayerWork, PoolHW  # noqa: E402

L, B_KV, MQ, F = 80, 4096, 16 * 1024, 8          # Hy3-preview (Table I, II)
P = 128 * 1024
PAGE = 64
GPU_PER_TOKEN = 1.75e-3                           # 논문의 GPU 시간 (토큰당, derived)
# 노드 수 -> (배선, stride): Fig. 4 caption (2/2: 4노드 ring, 그 위 ring+shortcut / 1/3: ring+cross).
# stride는 논문에 16노드(6)만 있어, 4·8노드는 Fig. 4(c)의 hop 수(2/2: 2,3 / 1/3: 1,2)가 나오는 값으로 골랐다.
WIRING = {"2/2": {4: ("ring", 2), 8: ("ring+shortcut", 3), 16: ("ring+shortcut", 6)},
          "1/3": {4: ("ring+cross", 2), 8: ("ring+cross", 3), 16: ("ring+cross", 6)}}
SPLIT = {"2/2": (2, 2), "1/3": (1, 3)}


def layer_time(nodes, wiring, stride=6, split="1/3", reach=None, c=0.5e-6, q=1, prefix=P, **hw):
    """한 요청(새 토큰 q, 앞부분 prefix)의 풀 쪽 시간 (L층 합계, 초)과 나눔."""
    pool = AttentionPool(PoolHW(nodes=nodes, reach=reach or 2 * nodes, wiring=wiring, stride=stride,
                                port_split=SPLIT[split], hop_cost=c, **hw))
    pages = np.arange(-(-prefix // PAGE))
    pool.place(pages, pages)                                   # 블록 번호 = 페이지 번호 (요청 하나)
    tok = np.minimum(PAGE, prefix - pages * PAGE).astype(float)
    ncards = nodes * 2
    attend = np.bincount(pool.card_of(pages), tok, ncards)
    work = LayerWork(attend, attend * q * F * B_KV, q, np.zeros(ncards), np.zeros(ncards), B_KV, MQ)
    return {k: v * L for k, v in pool.time(work).items()}


def pool_of(split, nodes, **kw):
    w, st = WIRING[split][nodes]
    return layer_time(nodes, w, st, split, **kw)


rows = []


def check(name, ours, paper, tol=0.02):
    ok = abs(ours - paper) <= max(tol * abs(paper), 0.006)
    rows.append((name, ours, paper, ok))


# ---- Fig. 4: 토큰당 시간 (ms), 닿는 카드 8, 16, 32 = 노드 4, 8, 16 ----
for nodes, read in zip((4, 8, 16), (7.23, 3.62, 1.81)):
    check(f"Fig4a read, N={2 * nodes}", pool_of("1/3", nodes)["read"] * 1e3, read)
check("Fig4b PCIe exchange", pool_of("1/3", 16)["exchange"] * 1e3, 1.94)
check("Fig4b exchange with r=0", pool_of("1/3", 16, pcie_rtt=0)["exchange"] * 1e3, 0.18, tol=0.05)
for split, relays in (("2/2", (0.16, 0.24, 0.32)), ("1/3", (0.08, 0.16, 0.24))):
    for nodes, relay in zip((4, 8, 16), relays):
        check(f"Fig4c relay {split} c=0.5us, N={2 * nodes}", pool_of(split, nodes)["relay"] * 1e3, relay)
check("Fig4c relay 2/2 c=1.26us, N=32", pool_of("2/2", 16, c=1.26e-6)["relay"] * 1e3, 0.81)
check("Fig4c relay 1/3 c=1.26us, N=32", pool_of("1/3", 16, c=1.26e-6)["relay"] * 1e3, 0.60)
for nodes, total in zip((4, 8, 16), (9.3, 5.7, 4.0)):
    check(f"Fig4d total 1/3, N={2 * nodes}", pool_of("1/3", nodes)["total"] * 1e3, total)

# ---- Fig. 5 / Table III: 16노드, c=0.5us 토큰당 (ms) ----
for name, w, st, split, paper in (("linear (H=15)", "linear", 6, "2/2", 4.95), ("ring+shortcut (H=4)", "ring+shortcut", 6, "2/2", 4.07),
                                  ("ring+cross (H=3)", "ring+cross", 6, "1/3", 3.99),
                                  ("doubled ring = ring hops (H=8)", "ring", 6, "1/3", 4.39)):
    check(f"TableIII {name}", layer_time(16, w, st, split)["total"] * 1e3, paper)
check("Fig5 switch s=1.44us", layer_time(16, "one-hop", c=1.44e-6)["total"] * 1e3, 3.98)


# ---- Eq. 9: 한계 c* — 시뮬레이터 시간이 같아지는 c를 찾음 (us) ----
def crossing(f, g, lo=1e-8, hi=50e-6):
    """f(c) - g(c) 의 부호가 바뀌는 c (이분 탐색)."""
    for _ in range(60):
        mid = (lo + hi) / 2
        if (f(lo) - g(lo)) * (f(mid) - g(mid)) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2 * 1e6


for split, (good, poor), papers in (("2/2", ("ring+shortcut", "linear"), (2.6, 5.9, 6.8)),
                                    ("1/3", ("ring+cross", "ring"), (4.8, 7.1, 8.5))):
    small = lambda c, w=good: layer_time(16, w, 6, split, reach=8, c=c)["total"]       # 4노드 묶음 (가까운 8장)
    wide = lambda c, w=good: layer_time(16, w, 6, split, c=c)["total"]                 # 풀 전체 32장, 좋은 배선
    worse = lambda c, w=poor: layer_time(16, w, 6, split, c=c)["total"]                # 풀 전체 32장, 나쁜 배선
    switch = lambda c: layer_time(16, "one-hop", c=1.44e-6)["total"] + 0 * c           # 스위치 s=1.44us
    onehop = lambda c: layer_time(16, "one-hop", c=c)["total"]                         # 이상적 한 hop (s=c)
    check(f"Eq9 c*_wire {split}", crossing(worse, small), papers[0], tol=0.03)
    # Eq. 8: 스위치(또는 이상적 한 hop)가 좋은 배선 32장보다 줄이는 시간이, 넓은 범위(32장)가 작은 묶음(8장)보다
    #        줄이는 시간과 같아지는 c
    gain_reach = lambda c: small(c) - wide(c)
    check(f"Eq9 c*_sw {split}", crossing(gain_reach, lambda c: wide(c) - switch(c)), papers[1], tol=0.03)
    check(f"Eq9 c*_1 {split}", crossing(gain_reach, lambda c: wide(c) - onehop(c)), papers[2], tol=0.03)

# ---- Table IV, V: 새 입력 875토큰 (s), 토큰당 (ms), 포화 ----
pool16 = dict(split="1/3", nodes=8)
check("TableIV new input, pool16 10TF (s)", pool_of(**pool16, q=875)["total"], 2.04)
check("TableIV new input, pool16 unlimited (s)", pool_of(**pool16, q=875, compute=1e30)["total"], 0.16)
check("TableIV new input, pool8 10TF (s)", pool_of("1/3", 4, q=875)["total"], 3.91)
tok16 = pool_of(**pool16)["total"]
check("TableV attention per token, 16 V80 (ms)", tok16 * 1e3, 5.71)
check("TableIV token time pool16 (ms)", (tok16 + GPU_PER_TOKEN) * 1e3, 7.46)
check("TableIV token time pool8 (ms)", (pool_of("1/3", 4)["total"] + GPU_PER_TOKEN) * 1e3, 11.00)
check("TableV per-session rate (tok/s)", 1 / (tok16 + GPU_PER_TOKEN), 134)
read16 = pool_of(**pool16)["read"]
check("TableV saturation (sessions)", (tok16 + GPU_PER_TOKEN) / read16, 2.1, tol=0.03)
check("TableV saturated total (tok/s)", 1 / read16, 276)

width = max(len(r[0]) for r in rows)
for name, ours, paper, ok in rows:
    print(f"{name:{width}s}  apsim {ours:9.3f}  paper {paper:8.2f}  {'OK' if ok else 'DIFF'}")
bad = [r for r in rows if not r[3]]
print(f"\n{len(rows) - len(bad)}/{len(rows)} match")
sys.exit(1 if bad else 0)
