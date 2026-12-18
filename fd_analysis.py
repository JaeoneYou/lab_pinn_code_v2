"""
FD 기준해 기반 분석 (CPU, 수 분)
 1) 격자·시간간격 독립성      -> 표(수치 검증)
 2) 공정창 지도 (출력 × 조사시간) -> 그림 7
 3) 국소·전역(Sobol) 민감도      -> 그림(민감도), 표
 4) 빔 프로파일(가우시안 vs 플랫탑) 샷 내 균일도 -> 그림 8
결과: results/fd_analysis.json, results/process_window.npz
"""
import json, time
import numpy as np
import generate_lab_data as G

X_BOND = 15e-6           # 칩 접합 영역 반폭(가정): x <= 15 um의 솔더를 본딩 대상으로 봄
out = {}

def metrics(ref):
    T = ref["T"][-1]; x = ref["x"]; sol = ref["mat"] == 1
    Ts = T[sol][:, x <= X_BOND]                         # 접합 영역 솔더 온도 (마지막 시점)
    Tsol_x = Ts.mean(0)
    in_win = np.mean((Tsol_x >= G.T_BOND_MIN) & (Tsol_x <= G.T_BOND_MAX))
    dTdx = np.abs(np.diff(Tsol_x)).max() / G.DX * 1e-6   # K/um
    return dict(peak=float(Ts.max()), min=float(Ts.min()), spread=float(Ts.max() - Ts.min()),
                in_window=float(in_win), max_grad_K_per_um=float(dTdx))

def run(q=8e7, rc=1e-6, t_on=1e-3, profile=None, **over):
    saved = {k: getattr(G, k) for k in over}
    for k_, v in over.items(): setattr(G, k_, v)
    G.T_ON = t_on; G.T_END = t_on
    G.SAVE_EVERY = max(1, int(round(t_on / G.DT)))
    try:
        ref = G.solve_fd(q, rc, verbose=False, profile=profile)
    finally:
        for k_, v in saved.items(): setattr(G, k_, v)
        G.T_ON = 1e-3; G.T_END = 2e-3; G.SAVE_EVERY = 5
    return ref

# 1) 격자 독립성
t0 = time.time(); grid = []
for d in (1.0e-6, 0.5e-6, 0.25e-6):
    for dt in (20e-6, 10e-6, 5e-6):
        r = run(DX=d, DY=d, DT=dt)
        grid.append(dict(dx_um=d * 1e6, dt_us=dt * 1e6, **metrics(r)))
        print("grid", grid[-1]["dx_um"], grid[-1]["dt_us"], round(grid[-1]["peak"], 2), flush=True)
out["grid"] = grid

# 2) 공정창 지도
qs = np.linspace(4e7, 1.4e8, 13); tons = np.linspace(0.2e-3, 2.0e-3, 10)
PW = {k: np.zeros((len(tons), len(qs))) for k in ("peak", "min", "in_window", "max_grad_K_per_um")}
for i, tn in enumerate(tons):
    for j, q in enumerate(qs):
        m = metrics(run(q=q, t_on=tn))
        for k_ in PW: PW[k_][i, j] = m[k_]
np.savez_compressed("results/process_window.npz", q=qs, t_on=tons, **PW)
print("process window done", round(time.time() - t0), "s", flush=True)

# 3) 민감도: y = 접합 영역 솔더 최고 온도 상승
names = ["k_glass", "k_solder", "k_GaN", "R_c", "q_peak", "beam_w"]
base = dict(k_glass=1.1, k_solder=57.0, k_GaN=130.0, R_c=1e-6, q_peak=8e7, beam_w=10e-6)

def model(p):
    L0 = [list(l) for l in G.LAYERS]
    L = [list(l) for l in L0]
    L[0][2], L[1][2], L[2][2] = p["k_glass"], p["k_solder"], p["k_GaN"]
    G.LAYERS = [tuple(l) for l in L]
    try:
        r = run(q=p["q_peak"], rc=p["R_c"], BEAM_W=p["beam_w"])
    finally:
        G.LAYERS = [tuple(l) for l in L0]
    return metrics(r)["peak"] - G.T0

y0 = model(base); local = {}
for n in names:
    up = dict(base); dn = dict(base); up[n] *= 1.05; dn[n] *= 0.95
    local[n] = float((model(up) - model(dn)) / (0.10 * base[n]) * base[n] / y0)
out["local_sensitivity"] = local; out["y0_rise"] = y0
print("local", local, flush=True)

from SALib.sample import saltelli
from SALib.analyze import sobol
prob = {"num_vars": len(names), "names": names,
        "bounds": [[0.8 * base[n], 1.2 * base[n]] if n != "R_c" else [1e-7, 3e-6] for n in names]}
X = saltelli.sample(prob, 32, calc_second_order=False)
Y = np.array([model(dict(zip(names, row))) for row in X])
Si = sobol.analyze(prob, Y, calc_second_order=False)
out["sobol"] = {n: dict(S1=float(Si["S1"][i]), ST=float(Si["ST"][i]), ST_conf=float(Si["ST_conf"][i]))
                for i, n in enumerate(names)}
out["sobol_runs"] = int(len(Y))
print("sobol", out["sobol"], flush=True)

# 4) 빔 프로파일: 같은 총 입열에서 가우시안 vs 플랫탑(8차 슈퍼가우시안)
x = (np.arange(int(round(G.LX / G.DX))) + 0.5) * G.DX
gauss = lambda xx: 8e7 * np.exp(-2 * xx**2 / G.BEAM_W**2)
P_g = gauss(x).sum()
R_ft = X_BOND * 1.1
ft_shape = lambda xx: np.exp(-2 * (xx / R_ft) ** 8)
scale = P_g / ft_shape(x).sum()
flat = lambda xx: scale * ft_shape(xx)
prof = {}
for name, f in (("gaussian", gauss), ("flat_top", flat)):
    r = run(profile=f)
    T = r["T"][-1]; sol = r["mat"] == 1
    prof[name] = dict(x_um=(r["x"] * 1e6).tolist(), T_solder=T[sol].mean(0).tolist(), **metrics(r))
out["beam_profile"] = prof
print("beam", {k: (round(v["peak"], 1), round(v["spread"], 1), v["in_window"]) for k, v in prof.items()})
json.dump(out, open("results/fd_analysis.json", "w"), indent=1)
print("done", round(time.time() - t0), "s")
