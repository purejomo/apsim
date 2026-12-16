# 요청 한 단계의 처리 방식(G/P/F/S)을 정한다 (docs/design.md 2장, 3.3절).
#   APSIM_POLICY        gpu-only (기본) | pool-home
#   APSIM_POOL_MAX_NEW  pool-home에서 풀로 보낼 새 토큰 수 한계 (기본 128)
import os
from enum import IntEnum

import numpy as np


class Mode(IntEnum):
    G = 0   # KV GPU, 계산 GPU
    P = 1   # KV 풀, 계산 풀
    F = 2   # KV 풀 -> GPU로 가져와 계산, 새 KV는 풀로 write-back
    S = 3   # 앞부분 풀 + 뒷부분 GPU, LSE로 합침 (아직 안 씀)


def policy() -> str:
    return os.environ.get("APSIM_POLICY", "gpu-only")


def route(query_lens: np.ndarray, seq_lens: np.ndarray) -> np.ndarray:
    """요청별 처리 방식. query_lens: 이번 단계 새 토큰 수, seq_lens: 새 토큰을 포함한 문맥 길이.

    pool-home: KV의 주인은 풀 (블록 장부가 아직 없어서, 이미 있는 KV는 모두 풀에 있다고 봄).
      새 토큰 <= 한계              -> P
      많음 + 앞부분 KV가 있음       -> F
      많음 + 처음 보는 요청         -> G"""
    name = policy()
    if name == "gpu-only":
        return np.full(len(query_lens), Mode.G, dtype=np.int8)
    if name == "pool-home":
        max_new = int(os.environ.get("APSIM_POOL_MAX_NEW", "128"))
        cached = seq_lens > query_lens
        return np.where(query_lens <= max_new, Mode.P, np.where(cached, Mode.F, Mode.G)).astype(np.int8)
    raise ValueError(f"APSIM_POLICY={name!r}: gpu-only or pool-home")
