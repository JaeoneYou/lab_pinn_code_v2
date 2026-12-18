# PINN 기반 열전달 해석 및 센서 데이터

## 1. 프로젝트 개요

본 저장소는 PINN(Physics-Informed Neural Network)을 활용한 열전달 해석 및 센서 데이터 기반 분석에 사용되는 데이터셋을 제공합니다.

현재 공개 데이터는 다음 두 종류로 구성됩니다.

- 유한차분법(FD, Finite Difference) 기준 온도장 데이터
- 센서 측정값을 모사한 노이즈 수준별 데이터

이 저장소의 데이터는 수치해석 결과와 센서 데이터를 이용한 PINN 학습·검증 및 역문제 분석에 활용할 수 있습니다.

> 참고: 이 문서는 현재 제공된 NPZ 파일의 배열 및 변수명을 기준으로 작성했습니다. 파일에 포함된 물리량의 단위, 재료 코드의 정의, 경계조건 등 확인되지 않은 정보는 임의로 지정하지 않았습니다.

## 2. 저장소 구성

```text
.
├── README.md
└── data/
    ├── fd_reference_P6e+07.npz
    ├── fd_reference_P8e+07.npz
    ├── fd_reference_P1e+08.npz
    ├── sensors_noise0pct.npz
    ├── sensors_noise1pct.npz
    ├── sensors_noise3pct.npz
    └── sensors_noise5pct.npz
```

실제 GitHub 저장소에서는 본문에 안내된 파일을 `data/` 폴더에 배치하는 것을 권장합니다.

## 3. 데이터 파일 설명

### 3.1 FD 기준 데이터

| 파일명 | 조건 |
|---|---|
| `fd_reference_P6e+07.npz` | `q_peak = 6 × 10^7` 조건의 FD 기준 데이터 |
| `fd_reference_P8e+07.npz` | `q_peak = 8 × 10^7` 조건의 FD 기준 데이터 |
| `fd_reference_P1e+08.npz` | `q_peak = 1 × 10^8` 조건의 FD 기준 데이터 |

FD 데이터에는 다음 변수가 포함되어 있습니다.

| 변수명 | 설명 |
|---|---|
| `x` | x 방향 공간 좌표 |
| `y` | y 방향 공간 좌표 |
| `t` | 시간 좌표 |
| `T` | FD 기준 온도장 |
| `mat` | 재료 또는 영역 구분 배열 |
| `q_peak` | 최대 열유속 관련 조건값 |
| `r_contact` | 접촉 열저항 관련 값 |
| `j_interface` | 계면 위치를 나타내는 인덱스 |

`T` 배열의 크기는 `(41, 122, 60)`입니다.

### 3.2 센서 데이터

| 파일명 | 노이즈 조건 |
|---|---:|
| `sensors_noise0pct.npz` | 0% |
| `sensors_noise1pct.npz` | 1% |
| `sensors_noise3pct.npz` | 3% |
| `sensors_noise5pct.npz` | 5% |

센서 데이터에는 다음 변수가 포함되어 있습니다.

| 변수명 | 설명 |
|---|---|
| `xs` | 센서의 x 방향 위치 |
| `ys` | 센서의 y 방향 위치 |
| `t` | 시간 좌표 |
| `T` | 노이즈가 반영된 센서 온도 데이터 |
| `T_clean` | 노이즈 적용 전 기준 센서 온도 데이터 |
| `noise` | 적용된 노이즈 관련 데이터 |
| `r_contact_true` | 데이터 생성에 사용된 참 접촉 열저항 값 |

센서 온도 배열 `T`의 크기는 `(41, 12)`입니다.

노이즈 비율은 파일명에 표시된 조건을 따릅니다. 노이즈의 구체적인 분포 및 적용 수식은 데이터 생성 코드 또는 실험 설정을 통해 별도로 확인해야 합니다.

## 4. NPZ 파일 불러오기

Python의 NumPy 라이브러리를 사용하여 데이터를 불러올 수 있습니다.

```python
import numpy as np

# FD 기준 데이터 불러오기
fd = np.load("data/fd_reference_P8e+07.npz")

print("FD variables:", fd.files)

x = fd["x"]
y = fd["y"]
t = fd["t"]
T = fd["T"]

print("T shape:", T.shape)

# 센서 데이터 불러오기
sensor = np.load("data/sensors_noise3pct.npz")

print("Sensor variables:", sensor.files)

xs = sensor["xs"]
ys = sensor["ys"]
sensor_t = sensor["t"]
sensor_T = sensor["T"]
sensor_T_clean = sensor["T_clean"]

print("Sensor T shape:", sensor_T.shape)
```

## 5. 활용 목적

현재 데이터 파일의 구성으로 다음과 같은 분석을 수행할 수 있습니다.

- FD 기준 온도장과 PINN 예측 온도장 비교
- 서로 다른 `q_peak` 조건에서의 온도장 변화 분석
- 노이즈 수준에 따른 센서 데이터 기반 PINN 성능 비교
- 센서 데이터와 기준 온도 데이터의 차이 분석
- 접촉 열저항 관련 역문제 및 매개변수 추정

위 항목은 데이터 변수 구성을 바탕으로 한 활용 예시이며, 각 분석의 실제 수행 여부와 결과는 별도의 코드 및 결과 파일로 확인해야 합니다.

## 6. 실행 환경

데이터를 불러오는 데 필요한 기본 패키지는 다음과 같습니다.

- Python 3
- NumPy

설치 예시:

```bash
pip install numpy
```

PINN 학습 및 수치해석 코드를 함께 공개하는 경우, 해당 코드에서 사용하는 PyTorch, SciPy, Matplotlib 등의 패키지와 버전을 `requirements.txt`에 별도로 기록하는 것을 권장합니다.

## 7. 데이터 및 실험 조건 관련 확인 사항

데이터의 정확한 해석과 재현성을 위해 다음 항목을 확정한 뒤 이 README를 보완해야 합니다.

1. `x`, `y`, `t` 좌표의 단위
2. `T` 및 `T_clean` 온도의 단위(°C 또는 K)
3. `q_peak`의 물리적 의미와 단위
4. `mat` 배열의 각 정수값이 의미하는 재료 또는 영역
5. `r_contact` 및 `r_contact_true`의 단위와 정의
6. `j_interface`가 가리키는 계면 인덱스의 기준(0-based 또는 1-based)
7. 센서 12개의 배치 위치 및 선정 기준
8. 1%, 3%, 5% 노이즈의 확률분포, 기준값 및 생성 방식
9. FD 해석의 초기조건, 경계조건, 물성치 및 격자 설정
10. 데이터 생성에 사용한 코드와 난수 시드(해당하는 경우)

확인되지 않은 값은 추정하여 기재하지 않는 것이 좋습니다.

## 8. 인용 및 출처

본 데이터셋을 연구, 보고서 또는 논문에서 사용하는 경우 이 GitHub 저장소의 URL과 데이터 버전을 함께 인용해 주세요.

논문 또는 보고서의 저자, 제목, 발행 정보 및 DOI가 확정되면 아래 항목을 실제 서지정보로 교체해 주세요.

- 저자: [저자명 입력]
- 제목: [연구 제목 입력]
- 발행 정보: [학술지/학회/학교 및 연도 입력]
- DOI 또는 공식 문서 URL: [해당하는 경우 입력]

## 9. 라이선스

현재 라이선스는 지정되지 않았습니다. 데이터의 공개 권한과 재배포 조건을 확인한 후 적절한 라이선스를 추가해 주세요. 라이선스를 지정하기 전에는 이용자가 재배포 및 상업적 이용 권한을 임의로 가정하지 않도록 안내하는 것이 좋습니다.
