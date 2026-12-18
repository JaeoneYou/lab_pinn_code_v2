# lab_pinn_code v2 (2차 수정판)

## 바뀐 점
- 전역 에너지 수지 손실(`--energy_w`), 유리층 2분할(`--glass_split`), Adam 16000회
- 파장 의존 흡수 위치(`--src top|ib|ia`): UV 전면 / NIR 전면 / NIR 후면
- 흡수율 역추정(`--inverse_abs`), FD 기반 역추정 기준선(`fd_inverse.py`)
- FD 해석해 검증(`fd_analytic_check.py`), 파장-재료 매칭 분석(`wavelength_analysis.py`)
- `run_all.py`가 실험 여러 개를 GPU에서 동시에 실행(`--jobs`), 이미 끝난 실험은 건너뜀(중단 후 재실행 가능)

## 실행 (Windows PowerShell)
```
cd C:\pinn
.\pinn-env\Scripts\Activate.ps1
tar -xf $HOME\Downloads\lab_pinn_code_v2.zip
cd lab_pinn_code_v2
python run_all.py --smoke --jobs 2     # 1~2분 설치 점검 (결과는 지우고 본 실행)
Remove-Item -Recurse results, logs
python run_all.py --jobs 4             # 본 실행
```

---
# 마이크로 LED LAB PINN 기말 리포트 코드

| 파일 | 역할 |
|---|---|
| generate_lab_data.py | FD 기준해(유한체적, 음해법)와 가상 센서 데이터 생성 |
| pinn_lab.py | 층별 영역분할 PINN (순문제·역문제·기준선·절제 실험 옵션) |
| fd_analysis.py | 격자 독립성, 공정창 지도, 국소·Sobol 민감도, 빔 프로파일 |
| summarize.py | results/*.json -> 본문 Table 3 수치 |
| make_figs.py | figs/ 그림 9개 생성 |
| run_all.py | 전체 재현, Windows·Linux 공통 (GPU 있으면 자동 사용) |
| run_all.sh | 같은 내용의 Linux용 bash 버전 |

## 실행
    pip install torch numpy scipy matplotlib SALib   # torch는 pytorch.org에서 CUDA 버전에 맞게
    python run_all.py                                # 초안과 같은 설정
    python run_all.py --iters 20000 --lbfgs 3000 --width 64 --n_pde 4000 --n_bc 1000   # 최종본 권장(GPU)

results/ 와 figs/ 에는 초안 작성에 쓴 CPU 예비 결과가 들어 있습니다.
물성값은 대략적인 문헌값이므로 최종본 전에 출처 있는 값으로 바꾸고 다시 실행하세요.
