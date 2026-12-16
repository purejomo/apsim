# mode=sum / pipelined 의 한 층 시간.  python3 tests/test_time_mode.py  (GPU 필요 없음)
import numpy as np

from apsim.pool import AttentionPool, LayerWork

pool = AttentionPool()
pool.configure(nodes=2, reach=4, wiring="ring")
z = np.zeros(4)
w = LayerWork(attend_tokens=np.array([1000.0, 0, 0, 2000.0]), attend_flops=z, query_tokens=4,
              fetch_tokens=z, write_tokens=np.array([0, 0, 50.0, 0]), kv_bytes=1024, query_bytes=2048)
t = pool.time(w)
parts = t["read"] + t["exchange"] + t["relay"] + t["fetch"] + t["write_back"]
assert np.isclose(t["total"], parts)

pool.configure(mode="pipelined")
t = pool.time(w)
hw = pool.hw
p = hw.pcie_rtt + t["relay"] + max(t["read"], 4 * 2048 / hw.pcie_query_bw)
assert np.isclose(t["total"], max(p, t["write_back"])) and t["total"] < parts
assert pool.time(LayerWork(z, z, 0, z, z, 1024, 2048))["total"] == 0      # 일 없는 단계

try:
    pool.configure(mode="overlap"); raise SystemExit("bad mode accepted")
except ValueError:
    pass
print("ok")

# full_exchange: 결과 반환(PCIe)과 다른 노드 카드의 QSFP를 더 센다. 끄면 위와 같고, 켜면 커진다.
pool = AttentionPool()
pool.configure(nodes=2, reach=4, wiring="ring")
h = pool.hops()
qpc = np.array([4.0, 4, 0, 4])
w = LayerWork(np.array([1000.0, 1000, 0, 1000]), z, 4, z, z, 1024, 2048, result_bytes=2048 + 8 * 16, query_per_card=qpc)
off = pool.time(w)["exchange"]
pool.configure(full_exchange=True)
on = pool.time(w)["exchange"]
hw = pool.hw
qsfp = 2 * hw.port_split[1] * hw.qsfp_bw
remote = qpc[h > 0].sum()
want = hw.pcie_rtt + max(4 * 2048 / hw.pcie_query_bw, remote * 2048 / qsfp) + max(4 * w.result_bytes / hw.pcie_query_bw,
                                                                                    remote * w.result_bytes / qsfp)
assert np.isclose(on, want) and on > off
print("ok full_exchange")
