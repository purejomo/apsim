# Settings

## Pool settings (`pool.json`)

Pass the file with `APSIM_POOL=configs/pool.json`, or pass a JSON string directly. Keys left out take the defaults from the paper's Table I. Keys starting with `_` are ignored, so they can hold notes. Bad values stop the server at startup.

| Key | Meaning | Default |
|---|---|---|
| `node` | id of this engine's GPU node | 0 |
| `nodes` | number of nodes in the pool (each node has V80 cards a and b) | 16 |
| `reach` | number of cards this node reaches (N), nearest first. Above the card count, all cards are used | 32 |
| `port_split` | split of a card's 4 ports into [same node, other nodes] | [1, 3] |
| `wiring` | the paper's `linear`, `ring`, `ring+shortcut`, `ring+cross`, `one-hop`; switchless's `ring_22`, `searched_22`, `searched_13`, `folded_hypercube_13` (pair j = node j; the last needs 8 nodes); or `custom` | `ring+cross` |
| `stride` | nodes skipped by `ring+shortcut` and `ring+cross` | 6 |
| `adjacency` | for `custom`: card id → neighbour card ids, listing every link including same-node a-b. Card id = node · 2 + (0 for a, 1 for b) | none |
| `stripe_pages` | consecutive pages placed on one card | 1 |
| `hop_cost` | one-way cost of one hop, c (s) | 0.5e-6 |
| `hbm_bw`, `compute` | card HBM read (B/s), card compute (FLOP/s) | 742e9, 10e12 |
| `hbm_capacity` | card HBM for KV (bytes). Only warned about | 30 GiB |
| `qsfp_bw`, `pcie_bw`, `pcie_query_bw`, `pcie_rtt` | QSFP, PCIe (bulk), PCIe (one query), PCIe round trip | 21.6e9, 50.1e9, 7.4e9, 22e-6 |
| `cards_per_node` | must be 2 | 2 |

Timing options. Off by default; with them on, times leave the paper's model on purpose (details in [../apsim/README.md](../apsim/README.md#timing-model)):

| Key | Meaning | Default |
|---|---|---|
| `mode` | `sum`: add all pool-side times (the paper). `pipelined`: transfers overlap the card read and only latencies add; P, fetch and write-back overlap each other | `sum` |
| `batch_share` | P requests in one step that share a block read it once | false |
| `full_exchange` | also count result bytes going back, and QSFP bandwidth to cards on other nodes | false |
| `send_new_kv` | also count the new tokens' K and V in the PCIe exchange | false |

`ring_22` and `searched_22` use 2 ports per card toward other nodes. Set `port_split: [2, 2]` with them, or fetch, write-back and `full_exchange` assume too many QSFP ports.

## Environment variables

| Variable | Meaning |
|---|---|
| `APSIM_POLICY` | `pool-home` (use the pool) or `gpu-only` (stock vLLM behaviour, default) |
| `APSIM_POOL_MAX_NEW` | most new tokens a request may have and still go to the pool (default 128). Above it, the request goes G or F |
| `APSIM_POOL` | pool settings: path to a JSON file, or a JSON string |
| `APSIM_LOG` | JSONL file for the per-step log (no log if unset) |
| `APSIM_POISON` | `1` fills the GPU KV with NaN after every step, to check the pool path (slow, for testing) |
