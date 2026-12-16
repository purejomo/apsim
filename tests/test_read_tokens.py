# 풀 읽기 양: batch_share면 한 단계에서 같은 블록을 한 번만 센다.  python3 tests/test_read_tokens.py  (GPU 필요 없음)
import numpy as np

from apsim.pool import AttentionPool

pool = AttentionPool()
pool.configure(nodes=2, reach=4, wiring="ring")
pool.place(np.arange(4), np.arange(4))                      # 블록 0..3 -> 카드 4장에 하나씩
# 요청 A: 블록 0,1(공유 앞부분), 2(16토큰 중 5개) / 요청 B: 블록 0,1(공유), 3(7개)
blocks = np.array([0, 1, 2, 0, 1, 3])
tokens = np.array([16, 16, 5, 16, 16, 7])
card = pool.card_of(np.arange(4))

each = pool.read_tokens(blocks, tokens)
assert each[card].tolist() == [32, 32, 5, 7] and each.sum() == tokens.sum()   # 요청마다 따로: 공유 블록 두 번

pool.configure(batch_share=True)
shared = pool.read_tokens(blocks, tokens)
assert shared[card].tolist() == [16, 16, 5, 7] and shared.sum() == 44          # 공유 블록 한 번
assert pool.read_tokens(blocks[:0], tokens[:0]).sum() == 0
print("ok")
