# SCOOT: LLM 추론 성능 자동 튜닝

SCOOT은 vLLM 설정을 바꿔가며 처리량, 첫 토큰 지연(TTFT), 출력 토큰당 지연(TPOT)을 측정하고 좋은 조합을 찾는 도구입니다. [WWW 2025 논문](https://arxiv.org/abs/2408.04323)의 구현을 vLLM 0.28.0 실행 환경에 맞게 수정한 프로젝트입니다.

아래는 **이미 실행 중인 Linux GPU / vLLM 0.28.0 컨테이너 안에 코드를 가져온 경우**의 사용 순서입니다. 1 → 8 순서대로 진행하세요. 명령은 모두 컨테이너 안의 **같은 Bash 터미널, 프로젝트 루트**에서 실행합니다. 각 단계가 성공한 다음 단계로 넘어가세요.

## 1. 프로젝트 위치와 vLLM 환경 확인

준비물은 컨테이너에 보이는 NVIDIA GPU, 내려받은 모델 디렉터리, 프로젝트와 함께 복사한 `lib/` 폴더입니다. 실제 튜닝용 데이터는 6단계에서 준비합니다. 모델은 이 컨테이너의 vLLM에서 `/v1/completions`로 실행 가능한 생성 모델이어야 합니다.

첫 줄의 프로젝트 경로를 실제 위치로 바꾸세요. 아직 튜너 가상환경을 활성화하지 않은 상태에서 실행합니다.

```bash
cd /work/SCOOT-SLO-Oriented-Performance-Tuning
export SCOOT_SERVER_PYTHON="$(python -c 'import sys; print(sys.executable)')"
"$SCOOT_SERVER_PYTHON" - <<'PY'
from importlib.metadata import version
import torch
assert version("vllm") == "0.28.0", "vLLM 0.28.0 환경에서 실행하세요"
assert torch.cuda.is_available(), "컨테이너에 GPU가 연결되어 있지 않습니다"
print("vLLM:", version("vllm"), "GPU 수:", torch.cuda.device_count())
PY
nvidia-smi
```

`python`이 vLLM Python이 아니라면 `SCOOT_SERVER_PYTHON`에 vLLM이 설치된 Python의 절대 경로를 직접 넣고 다시 확인하세요.

튜너가 보이는 GPU를 모두 사용해 여러 vLLM 인스턴스를 만들 수 있습니다. 다른 서비스와 GPU를 공유하면 메모리 부족과 측정 간섭이 생깁니다. 일부 GPU만 사용할 경우 **지금** `export CUDA_VISIBLE_DEVICES=0,1`처럼 컨테이너에 보이는 장치 번호로 제한하고 위 검사를 다시 실행하세요. 컨테이너 생성 시 할당받지 않은 GPU는 추가할 수 없습니다.

## 2. 튜너 전용 Python 설치

**컨테이너의 기존 vLLM 환경에 `requirements.txt`를 직접 설치하지 마세요.** 튜너의 Torch/Transformers 버전은 서버와 다릅니다. 기존 서버 Python은 그대로 두고 튜너용 Python 3.11을 만듭니다.

이 프로젝트의 `lib/`에 **Linux x86_64용 Python 3.11과 튜너 의존성**을 미리 받아 두었습니다. `lib/` 전체를 컨테이너로 복사한 뒤 다음 명령을 실행하면 패키지를 인터넷에서 받지 않고 설치합니다. 설치 공간은 묶음 크기와 별도로 충분히 확보하세요.

```bash
bash lib/install.sh
source .venv-tuner/bin/activate
python -c 'import sys, torch; print(sys.executable); print("튜너 GPU 수:", torch.cuda.device_count()); assert torch.cuda.is_available()'
python bo_scoot.py --help
```

설치 스크립트는 파일 체크섬을 확인하고 `.venv-tuner-python`에 Python을 풀어 `.venv-tuner`에 라이브러리를 설치합니다. 기존 vLLM Python은 유지됩니다. 대상은 **Linux x86_64 / glibc 2.28 이상**이며, 모델과 데이터는 별도입니다.

**`lib`의 대용량 파일은 Git에 포함하지 않습니다.** `git clone`이나 `git pull`만으로는 전달되지 않으므로 실제 `lib/` 폴더도 함께 복사하세요. 묶음 구성과 제약은 [lib 사용 안내](lib/README.md)를 참고하세요.

`lib/` 없이 온라인으로 설치할 때만 아래 대체 명령을 사용합니다. 위 오프라인 설치를 했다면 건너뛰세요.

```bash
"$SCOOT_SERVER_PYTHON" -m venv .venv-setup
.venv-setup/bin/python -m pip install uv
.venv-setup/bin/uv python install 3.11
.venv-setup/bin/uv venv --python 3.11 .venv-tuner
.venv-setup/bin/uv pip install --python .venv-tuner/bin/python -r requirements.txt
source .venv-tuner/bin/activate
```

이후 `python`은 튜너용이고, 서버는 1단계에서 저장한 `SCOOT_SERVER_PYTHON`으로 실행됩니다. `requirements-vllm.txt`는 여기서는 설치하지 않습니다. 온라인 대체 설치 참고: [uv Python 관리](https://docs.astral.sh/uv/guides/install-python/), [가상환경](https://docs.astral.sh/uv/pip/environments/).

## 3. 모델 경로와 고정값 설정

아래에서 모델 경로와 이름을 바꾸세요. 이름은 결과를 구분할 짧은 별칭으로, `/`와 공백 없이 지정합니다. 모델 디렉터리에는 가중치, config, tokenizer 파일이 있어야 합니다.

```bash
export SCOOT_MODEL_PATH="/models/my-model"
export SCOOT_MODEL_NAME="my-model"
export SCOOT_CONFIG="$PWD/tuner_conf/local.json"
export SCOOT_MIN_TP=1
export SCOOT_PP=1
export SCOOT_MAX_MODEL_LEN=4096
export SCOOT_BASE_PORT=18000
```

| 값 | 선택 방법 |
|---|---|
| `SCOOT_MIN_TP` | 모델이 올라가는 최소 TP. 한 GPU에 안 올라가는 모델은 2, 4 등으로 올립니다. |
| `SCOOT_PP` | 고정 pipeline parallel 수. 처음에는 1을 권장합니다. |
| `SCOOT_MAX_MODEL_LEN` | 모델이 지원하는 범위 안의 최대 입력+출력 토큰 수. 아래 ShareGPT 예제에는 최소 2048이 필요합니다. |
| `SCOOT_BASE_PORT` | 사용하지 않는 연속 포트 구간의 시작. 인스턴스 수만큼 포트를 사용합니다. |

TP는 1, 2, 4, … 중에서 탐색하며, **보이는 GPU 수가 `TP × PP`로 나누어떨어져야** 합니다. 예를 들어 GPU 4개, PP 1, 최소 TP 2이면 TP 2 또는 4를 탐색합니다.

다음 명령으로 개인 설정 파일을 만듭니다. 다시 실행하면 `tuner_conf/local.json`을 덮어쓰므로, 이후 직접 편집한 값이 있다면 이 단계를 건너뛰세요.

```bash
python - <<'PY'
import json, os
from pathlib import Path
config = {
    "server": {
        "pipeline_parallel_size": int(os.environ["SCOOT_PP"]),
        "gpu_memory_utilization": 0.9,
        "dtype": "auto",
        "max_model_len": int(os.environ["SCOOT_MAX_MODEL_LEN"]),
        "trust_remote_code": False,
        "enable_log_requests": False,
        "generation_config": "vllm",
        "shutdown_timeout": 30,
    },
    "benchmark": {
        "seed": 42, "temperature": 0.0, "top_p": 1.0,
        "ignore_eos": True, "max_concurrent_requests": 64,
    },
    "runtime": {
        "server_python": os.environ["SCOOT_SERVER_PYTHON"],
        "min_tp": int(os.environ["SCOOT_MIN_TP"]),
        "base_port": int(os.environ["SCOOT_BASE_PORT"]),
        "startup_timeout": 600, "benchmark_timeout": 3600,
        "client_drain_timeout": 30, "server_exit_timeout": 45,
        "group_term_timeout": 10, "force_kill_wait_timeout": 5,
        "cleanup_verify_timeout": 10,
    },
}
path = Path(os.environ["SCOOT_CONFIG"])
path.write_text(json.dumps(config, indent=2) + "\n")
print(path)
PY
```

고정값을 바꾸려면 이 JSON을 편집하면 됩니다. 예를 들어 메모리 사용 비율은 `server.gpu_memory_utilization`, 동시 요청 한도는 `benchmark.max_concurrent_requests`입니다. Remote code가 필요한 신뢰하는 모델은 `trust_remote_code`를 `true`로 바꾸세요. 위 환경변수는 **파일 생성에만 사용**되며, 생성 후 환경변수만 바꿔서는 설정이 바뀌지 않습니다.

## 4. 설정과 tokenizer 사전 확인

```bash
python - <<'PY'
import os, torch
from pathlib import Path
from transformers import AutoTokenizer
from runtime_config import load_config, tp_choices
config = load_config(os.environ["SCOOT_CONFIG"])
assert Path(os.environ["SCOOT_MODEL_PATH"]).is_dir(), "모델 경로를 확인하세요"
choices = tp_choices(torch.cuda.device_count(), config)
assert choices, "GPU 수, min_tp, pipeline_parallel_size 조합을 확인하세요"
tokenizer = AutoTokenizer.from_pretrained(
    os.environ["SCOOT_MODEL_PATH"],
    trust_remote_code=config["server"]["trust_remote_code"],
)
print("탐색할 TP:", choices)
print("tokenizer 확인:", tokenizer("Hello, this is a test.").input_ids)
print("사전 확인 성공")
PY
```

여기까지는 모델 가중치를 GPU에 올리지 않습니다. 실제 로딩과 서버 옵션 호환성은 다음 단계에서 확인합니다.

## 5. 작은 데이터로 한 번 실행해 보기

실제 데이터 준비 전에 16개 요청으로 **서버 기동 → 측정 → 종료 → 결과 저장**을 확인합니다. 아래 예제 데이터는 동작 확인용이며 실제 성능 판단용이 아닙니다.

```bash
mkdir -p data
python - <<'PY'
import json
from pathlib import Path
requests = [
    {"prompt": f"Explain one practical use of computers. Example number {i}.",
     "output_len": 32}
    for i in range(16)
]
Path("data/smoke.json").write_text(json.dumps(requests, indent=2))
PY
python -u bo_scoot.py \
  --config "$SCOOT_CONFIG" \
  --model_path "$SCOOT_MODEL_PATH" --model "$SCOOT_MODEL_NAME" \
  --dataset_path "$PWD/data/smoke.json" --dataset_name custom \
  --request_rate 2 --num_requests 16 \
  --total_resource smoke01 --bo_loop 1 --exp_num 1 --num_obj 3
```

`--bo_loop 1`은 기준 설정 한 번을 측정하는 검사입니다. 모델 로딩 때문에 요청 수가 적어도 몇 분 걸릴 수 있습니다. 성공하면 프로세스가 종료되고 출력된 결과 디렉터리에 `vllm-*.json`이 생깁니다. 기준 설정부터 실패하면 본 튜닝으로 넘어가지 말고 아래 문제 해결 표와 해당 디렉터리의 `logs/`를 확인하세요.

같은 명령을 다시 실행하면 기존 성공 이력을 재사용할 수 있습니다. 실제로 새 검사를 하려면 `--total_resource smoke02`처럼 이름을 바꾸세요.

## 6. 실제 데이터 준비 및 검사

여기서는 ShareGPT 형식의 JSON을 사용합니다. 실제 파일의 절대 경로와 요청 수를 지정하세요.

```bash
export SCOOT_DATASET_PATH="/data/sharegpt.json"
export SCOOT_REQUESTS=1000
export SCOOT_QPS=20
export SCOOT_RUN_NAME="run01"
```

필요한 JSON 구조는 다음과 같습니다. 각 대화의 첫 두 메시지를 입력과 출력 길이 계산에 사용합니다.

```json
[
  {
    "conversations": [
      {"from": "human", "value": "Explain how a computer network works in simple terms."},
      {"from": "gpt", "value": "A computer network connects devices so they can exchange information."}
    ]
  }
]
```

실제 tokenizer로 필터를 통과한 데이터가 요청 수 이상인지 검사합니다. 입력/출력 각각 4토큰 이상, 입력 1024토큰 이하, 입력+출력 2048토큰 이하인 샘플만 사용합니다.

```bash
python - <<'PY'
import os, random
from transformers import AutoTokenizer
from runtime_config import load_config
from clients.benchmark_serving import sample_sharegpt_requests
config = load_config(os.environ["SCOOT_CONFIG"])
tokenizer = AutoTokenizer.from_pretrained(
    os.environ["SCOOT_MODEL_PATH"],
    trust_remote_code=config["server"]["trust_remote_code"],
)
random.seed(config["benchmark"]["seed"])
count = int(os.environ["SCOOT_REQUESTS"])
samples = sample_sharegpt_requests(
    os.environ["SCOOT_DATASET_PATH"], count, tokenizer,
    config["benchmark"]["sharegpt_output_len"],
)
assert len(samples) == count, f"사용 가능 {len(samples)}개 < 요청 {count}개: 요청 수를 줄이거나 데이터를 추가하세요"
assert max(p + o for _, p, o in samples) <= config["server"]["max_model_len"], "max_model_len을 늘리세요"
print(f"데이터 확인 성공: {len(samples)}개")
PY
```

자체 데이터는 `[{"prompt": "질문 문자열", "output_len": 128}, ...]` 형식으로 만들고, 실행 시 `--dataset_name custom`을 사용해도 됩니다. 이 경우 위 ShareGPT 검사 대신 요청 수 이상의 항목이 있는지, 입력+출력이 `max_model_len` 이내인지 확인하세요. `output_len` 대신 `response` 문자열을 넣으면 tokenizer로 출력 길이를 계산합니다.

## 7. 본 튜닝 실행

```bash
python -u bo_scoot.py \
  --config "$SCOOT_CONFIG" \
  --model_path "$SCOOT_MODEL_PATH" --model "$SCOOT_MODEL_NAME" \
  --dataset_path "$SCOOT_DATASET_PATH" --dataset_name sharegpt \
  --request_rate "$SCOOT_QPS" --num_requests "$SCOOT_REQUESTS" \
  --total_resource "$SCOOT_RUN_NAME" \
  --bo_loop 30 --exp_num 1 --num_obj 3
```

| 인자 | 의미 |
|---|---|
| `--request_rate` | 초당 평균 요청 수(QPS). 양의 정수이며, 요청 간격은 확률적으로 생성합니다. |
| `--num_requests` | 후보 한 개를 측정할 때 보낼 요청 수 |
| `--total_resource` | 결과 구분용 이름. **GPU 수를 설정하는 인자가 아닙니다.** |
| `--bo_loop` | 기준 측정과 기존 이력을 포함한 전체 후보 평가 목표 수. 추가 실행 횟수가 아닙니다. |
| `--num_obj 1 / 2 / 3` | 처리량 / 처리량+TTFT / 처리량+TTFT+TPOT 최적화 |
| `--pressure_test` | 필요할 때 명령 끝에 추가. 설정의 동시 요청 한도를 적용하는 부하 모드 |

각 후보마다 모델을 새로 올리므로 전체 실행은 오래 걸릴 수 있습니다. `--bo_batch_size`는 1만 지원합니다.

## 8. 결과 보기, 중단 및 이어서 실행

시작 시 출력되는 `tune_res/scoot_v028_.../.../exp0`가 해당 실행의 결과 디렉터리입니다.

| 파일 | 확인할 내용 |
|---|---|
| `settings.json`, `runtime.json` | 실제 사용한 설정 스냅샷 |
| `vllm-*.json` | 측정과 정리가 모두 성공한 결과. `commit_state=committed` 확인 |
| `logs/*-client.log` | 요청 성공/실패, 클라이언트 오류 |
| `logs/*-<포트>.log` | vLLM 시작, 모델 로딩, CUDA OOM 등 서버 로그 |
| `manifest-*.json` | 해당 trial이 생성한 프로세스, GPU, 포트 정보 |
| `lifecycle-*.json` | 종료 단계와 실패 원인. 정상 정리 상태는 `CLEANED` |
| `pending-*.json` | 정리 전 임시 결과. 최적화 이력에 사용하지 않음 |

다음은 **가장 최근에 시작한 실행**의 성공 결과를 출력합니다. 다른 실행을 보려면 코드의 `directory`를 원하는 결과 디렉터리로 지정하세요.

```bash
python - <<'PY'
import json
from pathlib import Path
settings = list(Path("tune_res").glob("scoot_v028_*/**/settings.json"))
assert settings, "아직 실행 결과가 없습니다"
directory = max(settings, key=lambda p: p.stat().st_mtime).parent
print("결과 위치:", directory.resolve())
for path in sorted(directory.glob("vllm-*.json")):
    result = json.loads(path.read_text())
    if result.get("commit_state") != "committed":
        continue
    print(path.name,
          "처리량(req/s):", result.get("request_throughput"),
          "TTFT(ms):", result.get("mean_ttft_ms"),
          "TPOT(ms):", result.get("mean_tpot_ms"))
    keys = ("tp", "max_num_seqs", "max_num_batched_tokens", "block_size",
            "enable_chunked_prefill", "enable_prefix_caching", "disable_custom_all_reduce")
    print("  설정:", {key: result.get(key) for key in keys})
PY
```

처리량은 높을수록, TTFT/TPOT는 낮을수록 좋습니다. 다목적 최적화는 세 값 사이의 절충을 탐색하므로, 실제 서비스의 지연 요구를 만족하는 결과 중에서 선택하세요.

- **중단:** 실행 터미널에서 `Ctrl+C`를 한 번 누르고 정리가 끝날 때까지 기다립니다. 기본 설정에서는 정리에 최대 약 100초와 처리 여유가 필요할 수 있습니다. 두 번째 입력은 유예 단계를 건너뛰도록 요청합니다.
- **재개:** 7단계의 같은 명령을 다시 실행합니다. 성공 및 기록된 후보 실패 이력을 읽고 남은 횟수를 진행합니다. 총 50회까지 늘리려면 `--bo_loop 50`으로 바꿉니다.
- **처음부터:** `SCOOT_RUN_NAME`을 새로운 이름으로 바꿉니다. 같은 경로의 모델/데이터 내용을 교체했을 때도 반드시 새 이름을 사용하세요.
- **새 터미널:** 프로젝트 루트에서 `source .venv-tuner/bin/activate`를 실행하고 3·6단계의 경로/실행 환경변수를 다시 지정합니다. 기존 `local.json`은 다시 생성할 필요가 없습니다. GPU 선택도 동일하게 맞추세요.

## 여러 vLLM과 함께 사용할 때

튜너는 자신이 생성한 프로세스의 PID·생성 시각·프로세스 그룹을 추적해 종료합니다. 이름으로 전체 vLLM을 검색해 죽이지 않습니다. 종료는 요청 생성 중단 → 진행 중 요청 대기 → 서버 TERM → 남은 소유 그룹 TERM/KILL → 정리 확인 순서입니다. 정상 종료한 그룹에는 KILL을 보내지 않습니다.

다른 vLLM과 함께 실행하려면 **GPU와 포트 구간을 분리**하세요. 튜너 여러 개를 동시에 실행할 때는 각각 별도 설정 파일, `base_port`, 결과 이름을 사용하세요. 기존 외부 서버에 붙어서 측정하는 방식은 지원하지 않으며, Ray/원격 워커도 종료 관리 범위 밖입니다. 정리 실패는 다음 후보로 넘어가지 않고 튜닝을 중단합니다.

컨테이너를 새로 만들 수 있다면 `--init --stop-timeout 120`을 설정하고 튜너에 종료 신호가 전달되도록 주 프로세스로 실행하세요. 이미 실행 중인 컨테이너에 `docker exec`로 들어온 경우에는 컨테이너를 바로 내리지 말고 **튜너 터미널에서 먼저 Ctrl+C로 정리**하세요. 자세한 내용은 [종료 설계 문서](docs/graceful-shutdown-design.md)에 있습니다.

## 문제가 생겼을 때

| 증상 | 먼저 확인할 것 |
|---|---|
| `Expected vLLM 0.28.0` 또는 vLLM 모듈 없음 | `local.json`의 `runtime.server_python`이 기존 서버 Python의 절대 경로인지 확인 |
| `venv` / `ensurepip` 생성 오류 | 해당 컨테이너 Python의 venv 지원 패키지를 준비한 뒤 2단계 재시도 |
| 튜너 GPU 수가 0 / CUDA 오류 | GPU 컨테이너 할당, `CUDA_VISIBLE_DEVICES`, 튜너 Torch와 드라이버/GPU 호환성 확인 |
| `No valid TP × PP allocation` | GPU 수가 TP×PP로 나누어지는지, 최소 TP가 너무 크지 않은지 확인 |
| `Reference candidate failed` | 서버 로그 확인. CUDA OOM이면 최소 TP 증가, 최대 길이 감소 또는 GPU 확보 후 새 실행 |
| tokenizer/model type 오류 | 모델 tokenizer가 튜너의 Transformers 4.x에서 지원되는지, remote code가 필요한지 확인 |
| `Address already in use` | 다른 서비스와 겹치지 않는 연속 포트 구간으로 `runtime.base_port` 변경 |
| 서버 기동 timeout | 서버 로그에서 실제 오류 확인. 정상 로딩이 오래 걸릴 때만 `startup_timeout` 증가 |
| 요청 수 부족 / 일부 요청 실패 | 6단계 데이터 검사 및 client/server 로그 확인. 부족한 데이터를 성공으로 처리하지 않음 |
| 정리 실패 / `CleanupError` | `lifecycle-*.json`과 `manifest-*.json`으로 소유 프로세스·포트 확인. 다른 vLLM을 일괄 종료하지 말 것 |

## 설정 항목 참고

탐색 대상은 아래 7개입니다. 이 값들은 `server`의 고정값으로 넣을 수 없습니다.

| 탐색 파라미터 | 의미 |
|---|---|
| `tp` | tensor parallel 수 |
| `max_num_seqs` | 스케줄링할 최대 시퀀스 수 |
| `max_num_batched_tokens` | 배치 토큰 예산 |
| `block_size` | KV cache 블록 크기 |
| `enable_chunked_prefill` | chunked prefill 사용 여부 |
| `enable_prefix_caching` | prefix cache 사용 여부 |
| `disable_custom_all_reduce` | custom all-reduce 비활성화 여부 |

고정값은 `server`(PP, dtype, 메모리 비율, 모델 길이 등), `benchmark`(seed, sampling, 동시 요청 한도, 데이터 길이), `runtime`(Python, 최소 TP, 포트, timeout)으로 구분합니다. 전체 기본값은 [runtime.json](tuner_conf/runtime.json)에 있으며, 생략한 항목은 기본값을 사용합니다.

`server`에는 `quantization`, `kv_cache_dtype`, `enforce_eager` 같은 vLLM 옵션을 snake_case로 추가할 수 있습니다. 옵션의 실제 지원 여부는 서버가 검사합니다. 탐색 대상과 모델·포트·DP 등 튜너 관리 옵션은 지정할 수 없습니다. `scheduler_delay_factor`, `use_v2_block_manager`는 제거되었습니다. Chunked prefill과 prefix caching은 함께 활성화할 수 있습니다.

벤치마크는 단일 응답(`n=1`, `best_of=1`), beam search 비활성화, streaming 활성화로 동작합니다. 모델과 tokenizer 경로는 동일합니다. `max_model_len`을 생략하면 모델 config에서 읽습니다. 종료 timeout은 모두 초 단위이며 `server_exit_timeout`은 `server.shutdown_timeout`보다 커야 합니다.

명확한 CUDA OOM은 후보 실패로 학습합니다. 원인 불명 오류, timeout, 사용자 취소, 정리 실패는 튜닝을 중단합니다. 이전 형식 결과와 pending 파일은 이력 학습에서 제외합니다. SSE 청크 간격은 내부 토큰 간격과 다를 수 있으며 TPOT 계산은 서버의 completion token 수를 우선 사용합니다.

## 개발 검증 및 한계

```bash
python -m unittest discover -s tests -v
python -m compileall -q bo_scoot.py runtime_config.py benchmark_pipeline.py clients hebo
```

CPU 테스트는 설정 전달, SSE 처리, 실제 자식 프로세스 종료, 요청 drain/cancel, 성공 결과 commit과 실패 결과 미공개를 검증합니다. **실제 vLLM 0.28.0 GPU 컨테이너에서의 통합 실행은 별도 검증이 필요합니다.** GPU PID namespace 매핑과 VRAM 회수는 자동 검증하지 않으며 `gpu_check=unavailable`로 기록합니다. 5단계 실행 후 `nvidia-smi`에서도 사용한 GPU 상태를 확인하세요.

기존 `tune_entry.sh`는 유지되지만 처음에는 위 Python 명령을 사용하세요. 구형 positional `benchmark_pipeline.sh` 호출은 지원하지 않습니다. vLLM 패키지 내부에 `clients/api_server.py`를 복사할 필요가 없습니다.

참고: [vLLM 0.28.0 CLI](https://docs.vllm.ai/en/v0.28.0/cli/serve/), [completion protocol](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/entrypoints/openai/completion/protocol.py), [metrics](https://docs.vllm.ai/en/v0.28.0/design/metrics/).

## Citation

```bibtex
@article{Cheng2024TowardsSL,
  title={Towards SLO-Optimized LLM Serving via Automatic Inference Engine Tuning},
  author={Ke Cheng and Zhi Wang and Wen Hu and Tiannuo Yang and Jianguo Li and Sheng Zhang},
  journal={ArXiv},
  year={2024},
  volume={abs/2408.04323},
  url={https://api.semanticscholar.org/CorpusID:271768955}
}
```
