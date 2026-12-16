# apsim

V80 어텐션 풀(Attention Pool)을 흉내내는 vLLM 플러그인.
GPU 노드(H100 x8)의 KV를 여러 노드가 함께 쓰는 V80 카드 풀에 두고, 어텐션을 KV가 있는 카드에서 계산하는 구조를 vLLM 서빙 위에서 돌려 본다.

- **기능**: 풀로 보낸 요청의 어텐션 결과가 원래 vLLM과 비트까지 같다. 풀은 자기 KV 저장소를 따로 가지고, KV를 페이지 단위로 카드에 나눠 둔다.
- **시간**: 단계마다 풀 쪽 시간(카드 HBM 읽기, PCIe 교환, QSFP 중계, GPU로 가져오기, write-back)을 계산해 파일에 남긴다.
- 모델과 숫자는 논문 "Modeling Switchless KV Cache Pools"(Section II, Table I)를 따른다. 설계는 [docs/design.md](docs/design.md).

## 구조

```
apsim/
  __init__.py   vLLM 플러그인 등록 (--attention-backend CUSTOM 으로 켬)
  backend.py    vLLM FlashAttention 백엔드에서 요청을 GPU 경로와 풀 경로로 나눔
  routing.py    요청마다 처리 방식을 정함 (G/P/F)
  pool.py       풀 시뮬레이터: 카드 배치, 배선(hop 수), 시간 모델, 풀 KV 저장소
configs/pool.json   풀 설정 (하드웨어, 배선, 노드 번호)
scripts/paper_check.py   논문 수치를 시뮬레이터로 다시 내서 비교
tests/test_equivalence.py   출력이 원래 vLLM과 같은지 검사
docker/compose.yaml   개발용 컨테이너 (최신 vllm/vllm-openai 이미지 + apsim 설치)
results/            서빙할 때 단계 기록이 쌓이는 곳
```

### 요청의 처리 방식

| 방식 | KV 위치 | 계산 위치 | 언제 |
|---|---|---|---|
| G | GPU | GPU | 처음 보는 프롬프트의 큰 prefill. 새 KV는 풀로 write-back |
| P | 풀 | 풀 | decode, 새 토큰이 한계 이하인 요청 |
| F | 풀 → GPU | GPU | 앞부분 KV가 풀에 있고 새 토큰이 많은 요청. 앞부분 페이지를 풀에서 가져옴 |

## 준비

필요한 것: NVIDIA GPU, Docker(nvidia 런타임), `~/.cache/huggingface` 에 받아 둔 모델.

```bash
cd ~/Projects/apsim
docker compose -f docker/compose.yaml up -d --build
```

- 빌드할 때마다 최신 `vllm/vllm-openai:latest` 를 받고 apsim을 설치한다.
- 프로젝트 폴더가 컨테이너의 `/workspace/apsim` 에 연결되어 있어, 코드를 고치면 다시 빌드하지 않아도 반영된다 (`pyproject.toml` 을 바꿨을 때만 다시 빌드).
- 컨테이너는 대기만 하고, 밖으로 여는 포트는 없다. 명령은 `docker compose -f docker/compose.yaml exec apsim ...` 으로 컨테이너 안에서 실행한다.

## 서빙하며 시뮬레이션하기

### 1. 풀 설정

[configs/pool.json](configs/pool.json) 을 고친다. 적지 않은 값은 논문 Table I의 기본값을 쓴다.

| 키 | 뜻 | 기본값 |
|---|---|---|
| `node` | 이 엔진(GPU 노드)의 번호 | 0 |
| `nodes` | 풀의 노드 수 | 16 |
| `reach` | 이 노드가 닿는 카드 수 N | 32 |
| `port_split` | 카드 4포트를 [같은 노드, 다른 노드] 로 나눔 | [1, 3] |
| `wiring` | `linear`, `ring`, `ring+shortcut`, `ring+cross`, `one-hop` | `ring+cross` |
| `stride` | `ring+shortcut`, `ring+cross` 가 건너뛰는 노드 수 | 6 |
| `stripe_pages` | 카드 하나에 연달아 놓는 페이지 수 | 1 |
| `hop_cost` | hop 하나의 한 방향 비용 c (초) | 0.5e-6 |
| `hbm_bw`, `compute` | 카드 HBM 읽기 (바이트/초), 카드 연산 (FLOP/s) | 742e9, 10e12 |
| `qsfp_bw`, `pcie_bw`, `pcie_query_bw`, `pcie_rtt` | QSFP, PCIe(대량), PCIe(질의 하나), PCIe 왕복 | 21.6e9, 50.1e9, 7.4e9, 22e-6 |
| `send_new_kv` | PCIe 교환에 새 토큰의 K, V도 넣을지 (논문은 넣지 않음) | false |

### 2. 서버 띄우기 (터미널 1)

```bash
docker compose -f docker/compose.yaml exec \
  -e APSIM_POLICY=pool-home \
  -e APSIM_POOL=/workspace/apsim/configs/pool.json \
  -e APSIM_LOG=/workspace/apsim/results/pool_steps.jsonl \
  apsim vllm serve Qwen/Qwen3-0.6B --attention-backend CUSTOM \
    --gpu-memory-utilization 0.4 --kv-cache-memory-bytes 4294967296 --max-model-len 8192
```

| 환경변수 | 뜻 |
|---|---|
| `APSIM_POLICY` | `pool-home` (풀 사용) 또는 `gpu-only` (원래 vLLM과 같음, 기본값) |
| `APSIM_POOL_MAX_NEW` | 풀로 보낼 새 토큰 수 한계 (기본 128). 넘으면 G 또는 F |
| `APSIM_POOL` | 풀 설정: JSON 파일 경로 또는 JSON 문자열 |
| `APSIM_LOG` | 단계 기록을 쓸 JSONL 파일 경로 (없으면 쓰지 않음) |
| `APSIM_POISON` | `1` 이면 GPU KV를 단계마다 NaN으로 덮어 풀 경로를 검사 (느려짐, 검사용) |

- `--attention-backend CUSTOM` 을 줘야 apsim이 켜진다.
- 풀 저장소가 KV와 같은 크기를 GPU에 하나 더 쓰므로 `--kv-cache-memory-bytes` 로 KV 크기를 정한다.
- 서버가 뜨면 (`curl localhost:8000/health` 가 응답하면) 기록 파일을 비우고 시작하는 게 좋다. 시작할 때 vLLM이 미리 돌려 보는 단계도 기록되기 때문이다: `: > results/pool_steps.jsonl`

### 3. 요청 넣기 (터미널 2)

요청 하나:

```bash
docker compose -f docker/compose.yaml exec apsim curl -s localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":8}'
```

부하 (동시 요청 수 고정):

```bash
docker compose -f docker/compose.yaml exec apsim vllm bench serve --model Qwen/Qwen3-0.6B \
  --dataset-name random --random-input-len 512 --random-output-len 64 \
  --num-prompts 32 --max-concurrency 8
```

여기서 나오는 TTFT, TPOT, 처리량은 이 GPU에서 잰 값이다 (풀 시간으로 보정한 값이 아님).

### 4. 결과 보기 (호스트)

```bash
tail -f results/pool_steps.jsonl
```

한 줄이 한 단계다.

| 키 | 뜻 |
|---|---|
| `ts` | 단계를 만든 시각 (Unix 초) |
| `node` | 이 엔진의 노드 번호 |
| `modes` | 방식별 요청 수 `{"G", "P", "F", "S"}` |
| `query_tokens` | 풀로 간 질의 토큰 수 |
| `layers` | 풀에 넣는 층 수 |
| `layer_us` | 층 하나의 풀 쪽 시간 (µs): `read`, `exchange`, `relay`, `fetch`, `write_back`, `total` |
| `step_ms` | 풀에 넣는 층 전체의 합 (ms), 나눔은 위와 같음 |

### 5. 끄기, 설정 바꾸기

터미널 1에서 Ctrl+C. 다른 터미널에서 끄려면:

```bash
docker compose -f docker/compose.yaml exec apsim pkill -f "vllm serve"
```

설정을 바꾼 뒤에는 2단계부터 다시 한다.

## 검사

```bash
# 논문 수치 재현 (vLLM 없이, 1초 안): 논문 값 36개와 비교해 OK / DIFF
docker compose -f docker/compose.yaml exec apsim python3 scripts/paper_check.py

# 출력이 원래 vLLM과 같은지 (1~2분): 원래 FlashAttention, gpu-only, pool-home(NaN 검사 켬)을 비교해 PASS
docker compose -f docker/compose.yaml exec apsim python3 tests/test_equivalence.py
```

## 시간 모델

한 층, 한 단계의 풀 쪽 시간 (`apsim/pool.py` 의 `time()`):

- **P 계산** (논문 Eq. 2–4를 카드별 일로 넓힘)
  - `read` = 가장 늦은 카드의 max(KV 바이트 / B, 연산 / Φ)
  - `exchange` = r + 질의 바이트 / B_x
  - `relay` = 2 · H · c (H: 쓴 카드 중 가장 먼 카드까지의 hop 수)
- **F 가져오기, write-back** (논문 범위 밖, 가정): max(전체 바이트 / (2 · PCIe), 다른 노드 바이트 / (2 · o · Bq)) + r/2 + H · c
- 셋을 더한다 (겹침 없음, 논문처럼 보수적). GPU 자체 시간은 넣지 않는다.

## 한계

- 풀 저장소가 GPU 메모리를 KV만큼 더 쓴다.
- vLLM은 여전히 모든 요청에 GPU KV 블록을 잡는다. 풀 덕분에 GPU 자리를 덜 쓰는 용량 효과는 아직 없다.
- 카드 용량(30 GiB)이 넘치는지는 검사하지 않는다.
- 엔진 하나에 풀 하나. 여러 엔진(모델, 노드)이 같은 풀을 함께 쓰는 것과, 그때의 줄 서기는 아직 없다.
- 지원하는 배선: `linear`, `ring`, `ring+shortcut`, `ring+cross`, `one-hop`. hypercube 두 가지는 아직 없다.
- 풀에 넣는 층은 보통의 causal decoder 어텐션뿐이다. sliding window 등 다른 층은 KV를 GPU에 두고 원래대로 계산한다.

## 라이선스

Apache License 2.0. 전문은 [LICENSE](LICENSE).

Copyright 2026 Seokhun Jeon <seokhun.jeon@keti.re.kr>\
SW Platform Team, Korea Electronics Technology Institute (KETI)
