"""
전체 재현 스크립트 (Windows/Linux 공통) — 2차 수정판
  python run_all.py                 # 기본: GPU에서 4개 실험 동시 실행
  python run_all.py --jobs 2        # 동시 실행 수 조절 (GPU 메모리/속도에 맞게)
  python run_all.py --quick         # 빠른 점검용 (반복 수 1/8)
최종 설정: Adam 16000회 + L-BFGS 1000회, 전역 에너지 수지 손실(가중치 10), 유리층 2분할(경계 35 µm)
실험 구성
  - 제안 기법(UV 전면 흡수) 시드 5개
  - 절제 실험 7종 × 시드 5개 (에너지 손실, 유리층 분할, 열유속 스케일링, 점 집중, 재샘플링, L-BFGS, 유리층 가중치)
  - 단일 네트워크 기준선 시드 5개, 데이터 전용 MLP 1개
  - 역문제(R_c) 노이즈 0/1/3 %
  - 파장 의존 흡수: NIR 전면(칩/솔더 계면 흡수) 시드 5개, NIR 후면(유리/솔더 계면) 시드 5개
  - 역문제(R_c + 흡수율 동시 추정, NIR 전면) 노이즈 0/1/3 %
결과는 results/, 로그는 logs/, 그림은 figs/
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

PY = sys.executable
args = sys.argv[1:]
JOBS = 4
if "--jobs" in args:
    i = args.index("--jobs"); JOBS = int(args[i + 1]); del args[i:i + 2]
QUICK = "--quick" in args
SMOKE = "--smoke" in args            # 설치 점검용: 반복 20회, 시드 1개
BASE = ["--energy_w", "10", "--glass_split", "35", "--iters", "20" if SMOKE else ("2000" if QUICK else "16000"),
        "--lbfgs", "0" if SMOKE else ("100" if QUICK else "1000")]
SEEDS = range(1 if SMOKE else 5)
os.makedirs("results", exist_ok=True); os.makedirs("logs", exist_ok=True); os.makedirs("figs", exist_ok=True)
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

def run(script_args, log):
    """script_args = [스크립트, 실험별 옵션...]; 공통 옵션 BASE를 앞에, 실험별 옵션을 뒤에 둔다 (뒤 값이 우선)."""
    cmd = [PY] + script_args[:1] + (BASE if script_args[0] == "pinn_lab.py" else []) + script_args[1:]
    if os.path.exists(os.path.join("results", log[:-4] + ".json")) and script_args[0] == "pinn_lab.py":
        print(f"-- 건너뜀(이미 있음): {log[:-4]}", flush=True); return 0
    t0 = time.time()
    with open(os.path.join("logs", log), "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    print(f"{'완료' if p.returncode == 0 else '!! 실패'}: {log[:-4]} ({time.time()-t0:.0f}s)", flush=True)
    return p.returncode

import torch
print("GPU 사용:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", "| 동시 실행", JOBS)

for s in (["generate_lab_data.py", "--out", "data"], ["fd_analysis.py"], ["fd_analytic_check.py"], ["wavelength_analysis.py"], ["fd_inverse.py"]):
    run(s, s[0].replace(".py", ".log"))

import numpy as np
import generate_lab_data as G
out = []
for rc in [0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5]:
    r = G.solve_fd(8e7, rc, verbose=False); i = int(np.argmin(abs(r["t"] - 1e-3))); T = r["T"][i]
    out.append(dict(rc=rc, solder_peak=float(T[r["mat"] == 1].max()), gan_peak=float(T[r["mat"] == 2].max())))
json.dump(out, open("results/rc_sweep.json", "w"))

jobs = []
for s in SEEDS:
    sd = ["--seed", str(s)]
    jobs += [
        sd + ["--tag", f"proposed_s{s}"],
        sd + ["--mode", "single", "--no-norm", "--flux_w", "1", "--glass_w", "1", "--energy_w", "0", "--glass_split", "0", "--tag", f"vanilla_s{s}"],
        sd + ["--energy_w", "0", "--tag", f"abl_noenergy_s{s}"],
        sd + ["--glass_split", "0", "--tag", f"abl_nosplit_s{s}"],
        sd + ["--flux_w", "1", "--tag", f"abl_noflux_s{s}"],
        sd + ["--no-norm", "--flux_w", "1", "--tag", f"abl_nonorm_s{s}"],
        sd + ["--no-resample", "--tag", f"abl_noresample_s{s}"],
        sd + ["--lbfgs", "0", "--tag", f"abl_nolbfgs_s{s}"],
        sd + ["--glass_w", "1", "--tag", f"abl_noglassw_s{s}"],
        sd + ["--src", "ib", "--tag", f"nirfront_s{s}"],
        sd + ["--src", "ia", "--tag", f"nirback_s{s}"],
    ]
for n, nz in (("0", "0"), ("1", "0.01"), ("3", "0.03")):
    jobs += [["--inverse", "--noise", nz, "--tag", f"inv_n{n}"],
             ["--src", "ib", "--inverse", "--inverse_abs", "--data_w", "1000", "--noise", nz, "--tag", f"invabs_n{n}"]]
jobs.append(["--mode", "data", "--lbfgs", "0", "--energy_w", "0", "--glass_split", "0", "--tag", "dataonly"])

print(f"PINN 실험 {len(jobs)}개 시작", flush=True)
with ThreadPoolExecutor(JOBS) as ex:
    codes = list(ex.map(lambda j: run(["pinn_lab.py"] + j, j[-1] + ".log"), jobs))
print(f"실패 {sum(c != 0 for c in codes)}개", flush=True)

run(["summarize.py"], "summary.txt")
run(["make_figs.py"], "make_figs.log")
print(open("logs/summary.txt", encoding="utf-8", errors="replace").read())
print("완료: results/ 와 figs/ 를 확인하세요")
