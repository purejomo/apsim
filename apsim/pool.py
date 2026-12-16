# 어텐션 풀 시뮬레이터 (모델: "Modeling Switchless KV Cache Pools", Section II).
#   노드마다 H100 8장 + V80 2장(a, b). KV는 페이지(vLLM KV 블록) 단위로 카드에 놓이고, 풀에 넣는 모든 층에서 같은 카드.
#   층마다 GPU가 질의를 PCIe로 보내면 각 카드가 자기 페이지를 계산하고, 부분 결과(m, l, o)가 QSFP로 돌아오며 합쳐진다.
#
# 기능(functional): 풀은 층마다 자기 KV 저장소(store)를 가진다.
#   write_back  새 K, V를 GPU KV 캐시에서 풀 저장소로
#   fetch       F 요청의 앞부분 페이지를 풀 저장소에서 GPU KV 캐시로
#   P 요청      풀 저장소에서 계산 (기본 경로와 같은 FlashAttention 커널 -> 결과가 비트까지 같음)
#   poison      단계가 끝나면 GPU 쪽 페이지를 NaN으로 덮음 (가져오기를 빠뜨리면 출력이 망가져 드러남)
# 시간(timing): 단계마다 카드별 일의 양(LayerWork)으로 한 층의 시간을 낸다 (time()).
#   P 계산      논문 Eq. 2–4: 가장 늦은 카드의 읽기/연산 + PCIe 교환(r + 질의/B_x) + hop 왕복(2Hc)
#               full_exchange=true 면 교환에 결과(o, m, l)가 돌아오는 바이트와 QSFP 대역폭도 셈 (time() 참고)
#   F 가져오기, write-back  (논문 범위 밖, 여기서 세운 가정) 노드의 PCIe 링크들과 QSFP 들어오는 포트 중
#                           병목 + 한 방향 PCIe 지연(r/2) + 가장 먼 카드의 hop(Hc)
#   mode=sum: 셋을 차례로 더한다 (겹침 없음, 논문처럼 보수적). mode=pipelined: 겹친다 (time() 참고). GPU 자체 시간은 넣지 않는다.
#
# 밖에서 넣는 설정 (vllm serve 를 띄울 때 환경변수로):
#   APSIM_POOL  PoolHW 값과 node 를 담은 JSON 문자열 또는 JSON 파일 경로 (예: configs/pool.json)
#   APSIM_LOG   단계 기록을 한 줄씩 쓸 JSONL 파일 경로
import json
import os
import time as _time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
import torch


@dataclass
class PoolHW:
    """논문 Table I, Section III 의 값 (measured / assumed / swept 는 논문의 근거)."""
    nodes: int = 16                  # 풀의 노드 수 (4, 8, 16)
    cards_per_node: int = 2          # V80 a, b
    reach: int = 32                  # N: 한 노드가 닿는 카드 수 (8, 16, 32)
    port_split: tuple = (1, 3)       # i/o: 카드 4포트 중 같은 노드 카드로 i, 다른 노드로 o
    wiring: str = "ring+cross"       # linear | ring | ring+shortcut | ring+cross | one-hop  (Fig. 2)
                                     # | ring_22 | searched_22 | searched_13 | folded_hypercube_13 (switchless, 쌍 = 노드)
                                     # | custom (adjacency)
    adjacency: dict | None = None    # wiring=custom: 카드 번호 -> 이웃 카드 번호들 (양방향으로 넣음)
    stride: int = 6                  # ring+shortcut, ring+cross 가 건너뛰는 노드 수
    stripe_pages: int = 1            # 카드 하나에 연달아 놓는 페이지 수 (1: 페이지마다 다음 카드)
    hbm_bw: float = 742e9            # B: 카드 HBM 읽기 (measured, 최대 819 GB/s)
    hbm_capacity: float = 30 * 2**30 # 카드에서 KV에 쓸 수 있는 HBM (assumed)
    compute: float = 10e12           # Φ: 카드 연산 FLOP/s (assumed, 5–100 TFLOPS)
    qsfp_bw: float = 21.6e9          # Bq: QSFP 포트 (measured)
    pcie_bw: float = 50.1e9          # PCIe, 64 KiB 전송 (measured)
    pcie_query_bw: float = 7.4e9     # Bx: 질의 하나를 보낼 때 PCIe 속도 (measured)
    pcie_rtt: float = 22e-6          # r: 층마다 PCIe 왕복 (derived)
    hop_cost: float = 0.5e-6         # c: hop 하나가 한 방향 경로에 더하는 시간 (swept, 0.1–10 µs)
    send_new_kv: bool = False        # 교환에 새 토큰의 K, V도 넣을지 (논문은 질의만 셈: False)
    mode: str = "sum"                # sum: 시간을 모두 더함 (논문) | pipelined: 서로 다른 자원을 쓰는 부분은 겹침
    batch_share: bool = False        # 한 단계에서 같은 블록을 보는 P 요청들의 질의를 묶어, 그 블록을 HBM에서 한 번만 읽음
    full_exchange: bool = False      # 교환에 결과가 돌아오는 바이트와 QSFP 대역폭도 셈 (논문은 질의/B_x 만: False)


def card_hops(hw: PoolHW, node: int) -> np.ndarray:
    """노드 node의 두 카드(0 hop)에서 모든 카드까지의 QSFP hop 수 (배선 그래프에서 BFS).
    카드 번호 = 노드 * 2 + (0: a, 1: b)."""
    n, total = hw.nodes, hw.nodes * hw.cards_per_node
    if hw.wiring == "one-hop":                         # 이상적인 한 hop 네트워크: 다른 노드 카드는 모두 1 hop
        h = np.ones(total, dtype=np.int64)
        h[node * 2:node * 2 + 2] = 0
        return h
    a, b = (lambda k: 2 * (k % n)), (lambda k: 2 * (k % n) + 1)
    K = range(n)
    edges = [(a(k), b(k)) for k in K]                   # 같은 노드의 a-b
    if hw.wiring == "custom":
        if not hw.adjacency:
            raise ValueError("wiring custom needs adjacency")
        edges = [(int(u), int(v)) for u, vs in hw.adjacency.items() for v in vs]
        if not all(0 <= c < total for e in edges for c in e):
            raise ValueError(f"adjacency: card numbers must be 0..{total - 1}")
    elif hw.wiring in ("linear", "ring", "ring+shortcut", "ring+cross"):
        last = n - 1 if hw.wiring == "linear" else n
        edges += [(a(k), a(k + 1)) for k in range(last)]    # a 카드들의 고리 (linear 는 끊긴 사슬)
        if hw.wiring == "ring+shortcut":                    # b 카드는 stride 노드씩 건너뜀
            edges += [(b(k), b(k + hw.stride)) for k in K]
        else:
            edges += [(b(k), b(k + 1)) for k in range(last)]
        if hw.wiring == "ring+cross":                       # 세 번째 포트: a_k - b_(k+stride)
            edges += [(a(k), b(k + hw.stride)) for k in K]
    # switchless 배선 (쌍 j = 노드 j, ^ = XOR). 쌍 8개에서 찾은 배선이라 다른 노드 수에서는 최적이 아닐 수 있다.
    # shortcut: ring_22 의 a-b 링크 2개는 hop 만 보고 대역폭 2배는 세지 않음, QSFP를 링크별로 셀 때 넣을 것
    elif hw.wiring == "ring_22":
        edges += [(a(k), a(k + 1)) for k in K] + [(b(k), b(k + 1)) for k in K]
    elif hw.wiring == "searched_22":
        edges += [(a(k), a(k + 1)) for k in K] + [(b(k), b(k + 3)) for k in K]
    elif hw.wiring == "searched_13":
        edges += [(x(k), x(k + d)) for x in (a, b) for d in (1, 4) for k in K]
    elif hw.wiring == "folded_hypercube_13":
        if n != 8:
            raise ValueError("folded_hypercube_13 needs nodes=8")
        edges += [(a(k), a(k ^ d)) for d in (1, 2, 7) for k in K] + [(b(k), b(k ^ d)) for d in (4, 7, 1) for k in K]
    else:
        raise ValueError(f"wiring {hw.wiring!r}")
    adj = [[] for _ in range(total)]
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    h = np.full(total, -1, dtype=np.int64)
    todo = deque([2 * node, 2 * node + 1])
    h[2 * node] = h[2 * node + 1] = 0
    while todo:
        u = todo.popleft()
        for v in adj[u]:
            if h[v] < 0:
                h[v] = h[u] + 1
                todo.append(v)
    return h


@dataclass
class LayerWork:
    """한 단계, 풀에 넣는 층 하나의 카드별 일 (모든 풀 층에서 같음). 배열 길이 = 카드 수."""
    attend_tokens: np.ndarray        # P: 카드가 읽는 KV 토큰 수
    attend_flops: np.ndarray         # P: 카드의 연산량
    query_tokens: int                # P: 새 토큰(질의) 수
    fetch_tokens: np.ndarray         # F: 카드에서 GPU로 가져오는 KV 토큰 수
    write_tokens: np.ndarray         # G/F: GPU에서 카드로 내려보내는 새 KV 토큰 수
    kv_bytes: int                    # b: 토큰 하나, 층 하나의 KV 바이트
    query_bytes: int                 # m_q: 질의 토큰 하나, 층 하나의 바이트
    result_bytes: int = 0            # m_r: 결과 토큰 하나(o + m, l), 층 하나의 바이트 (full_exchange 에서만 씀)
    query_per_card: np.ndarray | None = None   # P: 카드마다 받는 질의 토큰 수 (그 카드의 블록을 보는 요청들의 새 토큰 합)


@dataclass
class AttentionPool:
    hw: PoolHW = field(default_factory=PoolHW)
    node: int = 0                    # 이 엔진(GPU 노드)의 번호
    page_card: np.ndarray = field(default_factory=lambda: np.full(0, -1, dtype=np.int64))   # KV 블록 -> 카드
    store: dict = field(default_factory=dict)        # 층 이름 -> 풀 KV 저장소 (vLLM KV 캐시와 같은 모양)
    log: deque = field(default_factory=lambda: deque(maxlen=100_000))   # 최근 단계들: dict(work, time, layers, modes)
    log_path: str | None = None                      # 단계 기록 JSONL 파일
    _hops: np.ndarray | None = None
    _cards: np.ndarray | None = None

    @classmethod
    def from_env(cls) -> "AttentionPool":
        """APSIM_POOL, APSIM_LOG 환경변수로 만든 풀."""
        pool = cls(log_path=os.environ.get("APSIM_LOG") or None)
        if pool.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(pool.log_path)), exist_ok=True)
        spec = os.environ.get("APSIM_POOL", "").strip()
        if spec:
            values = json.loads(spec) if spec.startswith("{") else json.load(open(spec))
            pool.node = int(values.pop("node", 0))
            if "port_split" in values:
                values["port_split"] = tuple(values["port_split"])
            pool.configure(**{k: v for k, v in values.items() if not k.startswith("_")})
        return pool

    def record(self, work: "LayerWork", t: dict, layers: int, modes: dict, **extra) -> None:
        """단계 하나를 기록한다 (메모리 + APSIM_LOG 파일). 시간은 한 층 값, step_ms 는 풀 층 전체 합.
        파일이 비어 있으면 먼저 설정 줄({"config": ...})을 쓴다 (워밍업 뒤에 파일을 비워도 다시 들어감).
        work 에 카드별 일을 넣어 두어 scripts/recalc.py 가 GPU 없이 시간을 다시 낼 수 있다."""
        self.log.append(dict(work=work, time=t, layers=layers, modes=modes))
        if self.log_path:
            line = dict(ts=_time.time(), node=self.node, modes=modes, layers=layers, query_tokens=work.query_tokens,
                        layer_us={k: round(v * 1e6, 3) for k, v in t.items()},
                        step_ms={k: round(v * layers * 1e3, 4) for k, v in t.items()}, **extra,
                        work={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(work).items()})
            with open(self.log_path, "a") as f:
                if f.tell() == 0:
                    f.write(json.dumps(dict(config=asdict(self.hw), node=self.node)) + "\n")
                f.write(json.dumps(line) + "\n")

    def configure(self, **kw):
        """하드웨어·배선 숫자를 바꾼다 (첫 단계 전에)."""
        for k, v in kw.items():
            if not hasattr(self.hw, k):
                raise ValueError(f"PoolHW has no {k!r}")
            setattr(self.hw, k, v)
        if self.hw.mode not in ("sum", "pipelined"):
            raise ValueError(f"mode {self.hw.mode!r}: sum or pipelined")
        if self.hw.cards_per_node != 2:      # 배선과 카드 번호(노드 * 2 + a|b)가 2장을 가정
            raise ValueError("cards_per_node must be 2")
        self._hops = self._cards = None

    # ---- 배치: 페이지를 어느 카드에 둘지 ----
    def hops(self) -> np.ndarray:
        if self._hops is None:
            self._hops = card_hops(self.hw, self.node)
        return self._hops

    def cards(self) -> np.ndarray:
        """이 노드가 닿는 카드 reach장, 가까운(hop이 적은) 순서."""
        if self._cards is None:
            h = self.hops()
            order = np.lexsort((np.arange(len(h)), h))
            self._cards = order[h[order] >= 0][:self.hw.reach]          # 배선으로 닿지 않는 카드(-1)는 뺀다
            if len(self._cards) < min(self.hw.reach, len(h)):          # reach > 카드 수는 전부 쓰는 것으로 (전과 같음)
                raise ValueError(f"reach={self.hw.reach} but only {len(self._cards)} cards are connected to node {self.node}")
        return self._cards

    def card_of(self, blocks: np.ndarray) -> np.ndarray:
        """KV 블록들이 놓인 카드 (-1: 아직 없음)."""
        out = np.full(len(blocks), -1, dtype=np.int64)
        known = blocks < len(self.page_card)
        out[known] = self.page_card[blocks[known]]
        return out

    def place(self, blocks: np.ndarray, pages: np.ndarray) -> None:
        """KV 블록들(blocks)을 요청 안의 페이지 번호(pages)로 카드에 놓는다.
        같은 앞부분 페이지는 늘 같은 카드 -> 요청끼리 공유해도 한 벌."""
        if len(blocks) == 0:
            return
        need = int(blocks.max()) + 1
        if need > len(self.page_card):
            grown = np.full(max(need, 2 * len(self.page_card)), -1, dtype=np.int64)
            grown[:len(self.page_card)] = self.page_card
            self.page_card = grown
        cards = self.cards()
        self.page_card[blocks] = cards[(pages // self.hw.stripe_pages) % len(cards)]

    def read_tokens(self, blocks: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        """P 요청들이 이번 단계에 카드마다 읽는 KV 토큰 수. blocks, tokens: 요청별 (블록, 그 블록에서 읽는 토큰 수)를 이어 붙인 것."""
        if self.hw.batch_share and len(blocks):
            blocks, inv = np.unique(blocks, return_inverse=True)
            shared = np.zeros(len(blocks))
            np.maximum.at(shared, inv, tokens)       # 같은 블록은 한 번 (요청마다 읽는 길이가 다르면 긴 쪽)
            tokens = shared
        return np.bincount(self.card_of(blocks), tokens, self.hw.nodes * self.hw.cards_per_node).astype(float)

    # ---- 시간 ----
    def _move(self, tokens: np.ndarray, kv_bytes: int) -> float:
        """카드들과 GPU 노드 사이에 KV를 옮기는 시간 (가정: 노드의 두 카드 PCIe와 QSFP 들어오는 포트에 고르게)."""
        if not tokens.any():
            return 0.0
        hw, h = self.hw, self.hops()
        total = tokens.sum() * kv_bytes
        remote = tokens[h > 0].sum() * kv_bytes
        ports = hw.cards_per_node * hw.port_split[1]
        return (max(total / (hw.cards_per_node * hw.pcie_bw), remote / (ports * hw.qsfp_bw))
                + hw.pcie_rtt / 2 + h[tokens > 0].max() * hw.hop_cost)

    def time(self, w: LayerWork) -> dict:
        """한 층의 풀 쪽 시간(초)과 그 나눔."""
        hw, h = self.hw, self.hops()
        t = dict(read=0.0, exchange=0.0, relay=0.0, fetch=0.0, write_back=0.0)
        if w.query_tokens:
            per_card = np.maximum(w.attend_tokens * w.kv_bytes / hw.hbm_bw, w.attend_flops / hw.compute)
            t["read"] = float(per_card.max())                                           # 가장 늦은 카드
            sent = w.query_bytes + (w.kv_bytes if hw.send_new_kv else 0)
            t_in, t_out = w.query_tokens * sent / hw.pcie_query_bw, 0.0
            if hw.full_exchange:
                # 결과가 돌아오는 PCIe, 그리고 다른 노드 카드와 오가는 질의·부분 결과의 QSFP (노드의 바깥 포트들에 고르게).
                # shortcut: 부분 결과를 길에서 합치는 것(링크당 한 벌)은 세지 않음 -> 위쪽 한계, 링크별 계산을 넣을 때 고칠 것
                per_card = w.query_tokens * (w.attend_tokens > 0) if w.query_per_card is None else w.query_per_card
                remote = float(per_card[h > 0].sum())
                qsfp = hw.cards_per_node * hw.port_split[1] * hw.qsfp_bw
                t_in = max(t_in, remote * sent / qsfp)
                t_out = max(w.query_tokens * w.result_bytes / hw.pcie_query_bw, remote * w.result_bytes / qsfp)
            t["exchange"] = hw.pcie_rtt + t_in + t_out
            t["relay"] = 2 * float(h[w.attend_tokens > 0].max()) * hw.hop_cost
        t["fetch"] = self._move(w.fetch_tokens, w.kv_bytes)
        t["write_back"] = self._move(w.write_tokens, w.kv_bytes)
        if hw.mode == "sum":
            t["total"] = sum(t.values())
        else:
            # pipelined: P 안에서 질의 전송과 카드 읽기·연산이 겹치고 지연(PCIe 왕복, hop)만 더함.
            #            P, F 가져오기, write-back은 서로 다른 요청·방향이라 겹침 -> 가장 느린 것
            p = hw.pcie_rtt + t["relay"] + max(t["read"], t_in, t_out) if w.query_tokens else 0.0
            t["total"] = max(p, t["fetch"], t["write_back"])
        return t

    # ---- 기능 ----
    def _store(self, layer: str, kv_cache: torch.Tensor) -> torch.Tensor:
        st = self.store.get(layer)
        if st is None or st.shape != kv_cache.shape:
            st = self.store[layer] = torch.zeros_like(kv_cache)
        return st

    @staticmethod
    def _pages(t: torch.Tensor) -> torch.Tensor:
        return t.transpose(1, 2)                     # [블록, 블록 안 자리, KV head, 2D] (vLLM FlashAttention 배치)

    def write_back(self, layer, kv_cache, blocks: torch.Tensor, offsets: torch.Tensor):
        st = self._pages(self._store(layer, kv_cache))
        st[blocks, offsets] = self._pages(kv_cache)[blocks, offsets]

    def fetch(self, layer, kv_cache, blocks: torch.Tensor):
        self._pages(kv_cache)[blocks] = self._pages(self._store(layer, kv_cache))[blocks]

    def poison(self, kv_cache, blocks: torch.Tensor):
        self._pages(kv_cache)[blocks] = float("nan")


pool = AttentionPool.from_env()   # 프로세스 하나에 풀 하나 (여러 엔진이 함께 쓰는 것은 나중에)
