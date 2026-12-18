# PINN 기반 열전달 해석 및 역문제 연구

## 프로젝트 소개

이 저장소는 열전달 문제를 대상으로 유한차분법(Finite Difference, FD) 기준해석과 물리정보 신경망(Physics-Informed Neural Network, PINN) 기반 해석을 수행하기 위한 코드, 입력 데이터 및 결과물을 정리한 연구 프로젝트입니다.

저장소에는 데이터 생성·분석 코드, PINN 실행 코드, 역문제 분석 코드, 시각화 코드와 관련 결과가 포함되어 있습니다.

> **주의:** 본 README의 파일 설명은 파일명과 현재 저장소 구성을 기준으로 작성했습니다. 각 스크립트의 세부 입력 인자, 실행 순서 및 내부 구현은 코드 내용을 확인해 확정해야 합니다. 물리량의 단위나 실험 조건처럼 확인되지 않은 값은 임의로 기재하지 않았습니다.

## 저장소 구성

```text
lab_pinn_code_v2/
├── data/                    # FD 기준 데이터 및 센서 데이터
├── figs/                    # 분석 및 시각화 그림
├── results/                 # 계산·학습 결과
├── fd_analysis.py           # FD 결과 분석
├── fd_analytic_check.py     # FD 결과의 해석적 검토/검증
├── fd_inverse.py            # FD 기반 역문제 분석
├── generate_lab_data.py     # 연구 데이터 생성
├── make_figs.py             # 그림 생성
├── pinn_lab.py              # PINN 모델 및 학습 관련 코드
├── run_all.py               # 전체 작업 실행용 스크립트
├── run_rest.bat             # Windows 배치 실행 스크립트
├── summarize.py             # 결과 요약
├── wavelength_analysis.py   # 파장 관련 분석
├── README.md                # 프로젝트 설명서
└── .gitignore               # Git 추적 제외 규칙
```

## 주요 코드 설명

| 파일 | 용도 |
|---|---|
| `generate_lab_data.py` | 해석 및 학습에 사용할 데이터 생성 |
| `pinn_lab.py` | PINN 모델 구성 및 학습·예측 관련 작업 |
| `fd_analysis.py` | 유한차분법(FD) 결과 분석 |
| `fd_analytic_check.py` | FD 결과와 해석적 계산의 비교·검토 |
| `fd_inverse.py` | 역문제 계산 및 매개변수 추정 관련 작업 |
| `make_figs.py` | 분석 결과 그림 생성 |
| `wavelength_analysis.py` | 파장 관련 변수 또는 조건 분석 |
| `summarize.py` | 계산 결과 요약 |
| `run_all.py` | 여러 작업을 실행하는 통합 실행 스크립트 |
| `run_rest.bat` | Windows 환경에서 배치 작업 실행 |

각 스크립트의 정확한 실행 순서와 명령행 인자는 코드 내부의 설정 및 실행부를 확인한 뒤 사용하세요.

## 데이터 구성

`data/` 폴더에는 다음 유형의 NPZ 데이터가 포함됩니다.

### 1. FD 기준 데이터

| 파일명 | 조건 |
|---|---|
| `fd_reference_P6e+07.npz` | `q_peak = 6 × 10^7` |
| `fd_reference_P8e+07.npz` | `q_peak = 8 × 10^7` |
| `fd_reference_P1e+08.npz` | `q_peak = 1 × 10^8` |

FD 파일에 포함된 변수명:

- `x`, `y`: 공간 좌표
- `t`: 시간 좌표
- `T`: FD 기준 온도장
- `mat`: 재료/영역 구분 배열
- `q_peak`: 최대 열유속 관련 조건값
- `r_contact`: 접촉 열저항 관련 값
- `j_interface`: 계면 위치 인덱스

FD 온도장 `T`의 배열 크기는 `(41, 122, 60)`입니다.

### 2. 센서 데이터

| 파일명 | 노이즈 조건 |
|---|---:|
| `sensors_noise0pct.npz` | 0% |
| `sensors_noise1pct.npz` | 1% |
| `sensors_noise3pct.npz` | 3% |
| `sensors_noise5pct.npz` | 5% |

센서 파일에 포함된 변수명:

- `xs`, `ys`: 센서 위치 좌표
- `t`: 시간 좌표
- `T`: 센서 온도 데이터
- `T_clean`: 노이즈 적용 전 기준 온도 데이터
- `noise`: 노이즈 관련 데이터
- `r_contact_true`: 데이터 생성에 사용된 참 접촉 열저항 값

센서 온도 배열 `T`의 크기는 `(41, 12)`입니다.

**단위 및 생성 조건:** 좌표·시간·온도의 단위, 재료 코드 `mat`의 매핑, 열유속과 접촉 열저항의 단위, 노이즈 분포 및 생성 방식은 데이터 생성 코드와 모델 설정을 기준으로 확인해야 합니다.

## 데이터 불러오기 예시

Python과 NumPy를 사용해 NPZ 파일을 읽을 수 있습니다.

```python
import numpy as np

# FD 기준 데이터
fd = np.load("data/fd_reference_P8e+07.npz")
print("FD variables:", fd.files)

x = fd["x"]
y = fd["y"]
t = fd["t"]
T_fd = fd["T"]

print("FD temperature shape:", T_fd.shape)

# 센서 데이터
sensor = np.load("data/sensors_noise3pct.npz")
print("Sensor variables:", sensor.files)

xs = sensor["xs"]
ys = sensor["ys"]
t_sensor = sensor["t"]
T_sensor = sensor["T"]
T_clean = sensor["T_clean"]

print("Sensor temperature shape:", T_sensor.shape)
```

## 실행 환경 및 설치

기본 데이터 확인에는 Python 3와 NumPy가 필요합니다.

```bash
python -m pip install numpy
```

PINN 및 전체 분석 코드를 실행하는 데 필요한 추가 라이브러리는 각 Python 스크립트의 import 구문을 확인해 설치해야 합니다. 사용한 패키지와 버전을 정리한 `requirements.txt`를 함께 제공하면 실행 환경을 재현하기 쉽습니다.

## 실행 방법

현재 저장소에는 개별 분석 스크립트와 통합 실행용으로 보이는 `run_all.py`, Windows 배치 파일 `run_rest.bat`가 포함되어 있습니다.

실행 전에 다음을 확인하세요.

1. Python 실행 환경을 준비합니다.
2. 필요한 라이브러리를 설치합니다.
3. `data/` 폴더에 입력 데이터가 있는지 확인합니다.
4. 각 스크립트의 입력 경로와 실행 설정을 확인합니다.
5. 실행 후 생성되는 파일이 `figs/` 또는 `results/`에 저장되는지 확인합니다.

실제 실행 명령은 스크립트의 실행부에 정의된 인자와 작업 순서에 맞춰 사용하세요. 코드 확인 없이 특정 실행 순서를 가정하지 않습니다.

## 결과물

- `figs/`: 분석 및 시각화 그림
- `results/`: 계산 결과 및 학습 결과

각 결과 파일의 의미, 생성에 사용된 조건 및 재현 방법은 결과를 생성하는 코드와 함께 확인할 수 있도록 관리하는 것을 권장합니다.

## GitHub 공개 전 확인 사항

- 개인 PC의 절대 경로, 사용자 이름, 비밀번호, API 키 등 민감한 정보가 코드와 로그에 포함되어 있지 않은지 확인합니다.
- `data/`의 파일이 연구 목적으로 공개 가능한 데이터인지 확인합니다.
- `logs/`를 공개할 경우 불필요한 디버깅 정보나 개인 경로가 포함되어 있지 않은지 확인합니다.
- `__pycache__/`, 임시 파일 및 불필요한 자동 생성 파일은 저장소에서 제외합니다.
- 데이터와 결과 파일의 크기를 확인합니다. GitHub 일반 Git 저장소는 파일당 100 MB 제한이 있으므로 큰 파일은 Git LFS 사용 여부를 검토합니다.

## 인용

본 저장소의 코드 또는 데이터를 연구·보고서·논문에 사용하는 경우 저장소 URL, 사용한 데이터 파일명 및 코드 버전을 함께 기록해 주세요.

논문 정보가 확정되면 아래 항목을 실제 서지정보로 채워 넣으세요.

- 저자: [저자명]
- 연구 제목: [논문 또는 보고서 제목]
- 발행 정보: [학술지·학회·학교 및 연도]
- DOI 또는 공식 URL: [해당하는 경우]

## 라이선스

현재 저장소의 사용 및 재배포 조건은 별도 라이선스 파일을 통해 명시해야 합니다. 데이터와 코드의 공개 권한을 확인한 뒤 적절한 라이선스를 추가하세요. 라이선스가 지정되기 전에는 재배포 및 상업적 이용 가능 여부를 임의로 가정하지 마세요.
