# apsim 어텐션 백엔드: vLLM FlashAttention 백엔드에 어텐션 풀(pool.py)로 가는 가지를 더한 것.
# gpu-only 정책이면 FlashAttention 그대로. 풀 정책이면 KV의 주인은 풀이고, 층마다:
#   1. write-back  이번 단계 새 K, V (vLLM이 GPU KV 캐시에 막 씀) -> 풀 저장소
#   2. fetch       F 요청의 앞부분 페이지: 풀 저장소 -> GPU KV 캐시
#   3. G, F 요청   GPU KV 캐시에서 FlashAttention
#   4. P 요청      풀 저장소에서 FlashAttention (같은 커널이라 결과가 비트까지 같음)
#   5. APSIM_POISON=1 이면 GPU KV 캐시의 이번 단계 페이지를 NaN으로 덮음 (GPU가 단계 사이에 KV를 갖고 있지 않음을 확인)
# 페이지의 카드 배치와 이 단계의 풀 쪽 시간은 메타데이터를 만들 때(단계마다 한 번) 정한다.
import dataclasses
import os
import warnings

import numpy as np
import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.flash_attn import (FlashAttentionBackend, FlashAttentionImpl,
                                                   FlashAttentionMetadataBuilder)

from .pool import LayerWork, pool
from .routing import Mode, policy, route

POISON = os.environ.get("APSIM_POISON", "0") == "1"


def _subset(metadata, picked: np.ndarray, starts: np.ndarray, query_lens: np.ndarray, seq_lens: np.ndarray) -> dict:
    """요청 일부(picked)만 담은 FlashAttention 메타데이터와, 그 요청들의 토큰 자리."""
    device = metadata.query_start_loc.device
    rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in picked])
    q, s = query_lens[picked], seq_lens[picked]
    idx = torch.from_numpy(picked).to(device)
    rows_t = torch.from_numpy(rows).to(device)
    sub = dataclasses.replace(
        metadata, num_actual_tokens=len(rows), max_query_len=int(q.max()), max_seq_len=int(s.max()),
        query_start_loc=torch.from_numpy(np.concatenate([[0], np.cumsum(q)]).astype(np.int32)).to(device),
        seq_lens=metadata.seq_lens[idx], block_table=metadata.block_table[idx],
        slot_mapping=metadata.slot_mapping[rows_t], scheduler_metadata=None,
        num_decode_reqs=int((q == 1).sum()), num_prefill_reqs=int((q > 1).sum()),
        num_decode_tokens=int(q[q == 1].sum()), num_prefill_tokens=int(q[q > 1].sum()))
    return dict(metadata=sub, rows=rows_t)


def _tokens_per_page(npages: int, page: int, lo: int, hi: int) -> np.ndarray:
    """페이지마다 토큰 범위 [lo, hi) 에 드는 토큰 수."""
    starts = np.arange(npages) * page
    return np.clip(np.minimum(starts + page, hi) - np.maximum(starts, lo), 0, None)


class APoolMetadataBuilder(FlashAttentionMetadataBuilder):

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        model, parallel = vllm_config.model_config, vllm_config.parallel_config
        tp = parallel.tensor_parallel_size
        self.layers = len(layer_names)
        q_heads = model.get_num_attention_heads(parallel) * tp               # 모델 전체 (rank당 x TP)
        item = kv_cache_spec.dtype.itemsize
        self.kv_bytes = 2 * kv_cache_spec.num_kv_heads * tp * kv_cache_spec.head_size * item     # b
        self.query_bytes = q_heads * kv_cache_spec.head_size * item                              # m_q
        self.flops_per_kv = 4 * q_heads * kv_cache_spec.head_size           # 질의 하나가 KV 토큰 하나에 쓰는 연산
        self.result_bytes = self.query_bytes + 8 * q_heads                  # m_r: o + head마다 m, l (fp32)
        # 크기는 노드 전체(x TP)로 세므로 rank마다 같은 단계를 내놓는다 -> 기록은 rank 0만 (안 그러면 TP배로 중복)
        self.records = get_tensor_model_parallel_rank() == 0

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        """단계마다 나누는 방식이 달라지므로 어텐션은 CUDA graph 밖에서 (vLLM은 piecewise로 내려감)."""
        return AttentionCGSupport.NEVER

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        metadata.apsim = None
        if policy() == "gpu-only":
            return metadata
        m, page = common_attn_metadata, self.block_size
        R = m.num_reqs
        starts = m.query_start_loc_cpu[:R + 1].numpy()
        q = np.diff(starts)
        s = m.seq_lens_cpu_upper_bound[:R].numpy()                       # 추측 디코딩이 없으면 정확한 값
        modes = route(q, s)
        table = m.block_table_tensor[:R].cpu().numpy()

        ncards = pool.hw.nodes * pool.hw.cards_per_node
        attend_tok, attend_flops, query_card = np.zeros(ncards), np.zeros(ncards), np.zeros(ncards)
        fetch_tok, write_tok = np.zeros(ncards), np.zeros(ncards)
        fetch_blocks, all_blocks, read_blocks, read_tok = [], [], [], []
        for i in range(R):
            ctx, n = s[i] - q[i], -(-s[i] // page)
            blocks, pages = table[i, :n], np.arange(n)
            # 배치: 이번 단계에 처음부터 쓰이는 페이지(또는 아직 카드가 없는 페이지)를 카드에 놓는다
            fresh = (pages * page >= ctx) | (pool.card_of(blocks) < 0)
            pool.place(blocks[fresh], pages[fresh])
            cards = pool.card_of(blocks)
            all_blocks.append(blocks)
            if modes[i] == Mode.P:
                tok = _tokens_per_page(n, page, 0, s[i])
                read_blocks.append(blocks); read_tok.append(tok)
                query_card += q[i] * (np.bincount(cards, None, ncards) > 0)      # 이 요청의 질의는 자기 블록이 있는 카드로
                attend_flops += np.bincount(cards, tok * q[i] * self.flops_per_kv, ncards)
            else:
                write_tok += np.bincount(cards, _tokens_per_page(n, page, ctx, s[i]), ncards)
                if modes[i] == Mode.F:
                    fetch_tok += np.bincount(cards, _tokens_per_page(n, page, 0, ctx), ncards)
                    fetch_blocks.append(blocks[:-(-ctx // page)])
        if read_blocks:
            attend_tok = pool.read_tokens(np.concatenate(read_blocks), np.concatenate(read_tok))
        work = LayerWork(attend_tok, attend_flops, int(q[modes == Mode.P].sum()), fetch_tok, write_tok,
                         self.kv_bytes, self.query_bytes, self.result_bytes, query_card)
        t = pool.time(work)
        # 카드 용량: 카드에 놓인 블록 x 블록 바이트(풀 층 전체). 넘으면 경고만 (배치를 거절하지는 않음).
        # shortcut: vLLM이 해제한 블록도 번호가 다시 쓰일 때까지 세므로 위쪽 한계, 해제 이벤트를 받게 되면 뺄 것
        placed = pool.page_card[pool.page_card >= 0]
        card_gib = np.bincount(placed, None, ncards).max(initial=0) * page * self.kv_bytes * self.layers / 2**30
        if card_gib * 2**30 > pool.hw.hbm_capacity:
            warnings.warn(f"apsim: a pool card holds {card_gib:.1f} GiB > hbm_capacity", stacklevel=1)
        if self.records:
            pool.record(work, t, self.layers, {mm.name: int((modes == mm).sum()) for mm in Mode},
                        max_card_gib=round(float(card_gib), 4))

        device = metadata.slot_mapping.device
        slots = metadata.slot_mapping[:metadata.num_actual_tokens].long()
        as_tensor = lambda parts: (torch.from_numpy(np.unique(np.concatenate(parts))).to(device)
                                   if parts else None)
        to_pool = modes == Mode.P
        metadata.apsim = dict(
            write_blocks=slots // page, write_offsets=slots % page,
            fetch=as_tensor(fetch_blocks), poison=as_tensor(all_blocks), time=t,
            pool=_subset(metadata, np.flatnonzero(to_pool), starts, q, s) if to_pool.any() else None,
            gpu=_subset(metadata, np.flatnonzero(~to_pool), starts, q, s) if not to_pool.all() else None)
        return metadata


class APoolImpl(FlashAttentionImpl):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 풀에 넣는 층: 보통의 causal decoder 어텐션 (아니면 이 층의 KV는 GPU에 두고 FlashAttention 그대로)
        self.poolable = (self.attn_type == AttentionType.DECODER and self.alibi_slopes is None
                         and self.sliding_window == (-1, -1) and not self.logits_soft_cap
                         and self.sinks is None and self.kv_cache_dtype == "auto")

    def _run(self, layer, query, key, value, kv_cache, part, output):
        """part(요청 묶음)만 kv_cache에서 FlashAttention으로 계산해 output의 그 자리에 쓴다."""
        rows = part["rows"]
        out = torch.empty((len(rows),) + output.shape[1:], dtype=output.dtype, device=output.device)
        super().forward(layer, query[rows], key if key is None else key[rows], value if value is None else value[rows],
                        kv_cache, part["metadata"], out)
        output[rows] = out

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None,
                output_block_scale=None):
        a = getattr(attn_metadata, "apsim", None)
        if a is None or not self.poolable or kv_cache.numel() == 0 or output_scale is not None:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale,
                                   output_block_scale)
        name = getattr(layer, "layer_name", "")
        pool.write_back(name, kv_cache, a["write_blocks"], a["write_offsets"])
        if a["fetch"] is not None:
            pool.fetch(name, kv_cache, a["fetch"])
        if a["gpu"] is not None:
            self._run(layer, query, key, value, kv_cache, a["gpu"], output)
        if a["pool"] is not None:
            self._run(layer, query, key, value, pool._store(name, kv_cache), a["pool"], output)
        if POISON:
            pool.poison(kv_cache, a["poison"])
        return output


class APoolBackend(FlashAttentionBackend):

    @staticmethod
    def get_impl_cls():
        return APoolImpl

    @staticmethod
    def get_builder_cls():
        return APoolMetadataBuilder
