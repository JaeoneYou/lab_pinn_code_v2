"""
마이크로 LED 레이저 보조 본딩(LAB) 과도 열전달 PINN
 - 층별 영역분할(domain-decomposition) PINN: 유리 기판 / 솔더 접합층 / GaN 칩
 - 계면 열저항 R_c를 계면 조건으로 포함, 역문제에서는 R_c를 학습 변수로 추정
 - 기준선: 단일 네트워크 PINN, 데이터 전용 MLP
사용 예
  python pinn_lab.py --mode dd --iters 4000 --tag proposed
  python pinn_lab.py --mode single --iters 4000 --tag vanilla
  python pinn_lab.py --mode dd --no-resample --tag abl_noresample
  python pinn_lab.py --mode dd --no-norm --tag abl_nonorm
  python pinn_lab.py --mode dd --inverse --noise 0.01 --tag inv1
  python pinn_lab.py --mode data --tag dataonly
GPU가 있으면 자동으로 사용합니다.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import generate_lab_data as G

p = argparse.ArgumentParser()
p.add_argument("--mode", default="dd", choices=["dd", "single", "data"])
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--n_pde", type=int, default=1500, help="층당 PDE 점 수")
p.add_argument("--n_bc", type=int, default=400)
p.add_argument("--width", type=int, default=32)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--no-resample", action="store_true")
p.add_argument("--no-norm", action="store_true", help="잔차 정규화(Fourier 수 스케일링) 끔")
p.add_argument("--inverse", action="store_true")
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--q", type=float, default=8e7)
p.add_argument("--rc", type=float, default=1e-6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--glass_w", type=float, default=10.0, help="유리층 PDE 가중치")
p.add_argument("--flux_w", type=float, default=1000.0, help="계면 열유속 연속 가중치")
p.add_argument("--lbfgs", type=int, default=1000, help="Adam 후 L-BFGS 반복 수")
p.add_argument("--rc_lr", type=float, default=0.02, help="역문제 R_c(로그) 학습률")
p.add_argument("--ansatz", default="t", choices=["t", "sqrt"], help="초기조건 하드 제약 형태: θ=t*·N 또는 θ=√t*·N")
p.add_argument("--energy_w", type=float, default=0.0, help="전역 에너지 수지 손실 가중치 (0이면 끔)")
p.add_argument("--simfeat", action="store_true", help="유리층 네트워크에 열침투 상사변수 특징 erfc(η), exp(-η²) 추가")
p.add_argument("--causal", type=float, default=0.0, help="인과 가중치 ε (0이면 끔): 앞 시간 구간 잔차가 작아야 뒤 구간 학습")
p.add_argument("--particular", action="store_true", help="칩 네트워크에 상면 열유속을 만족하는 1D 반무한체 해석해 θ_p를 더함 (θ = θ_p + t*·N)")
p.add_argument("--src", default="top", choices=["top", "ib", "ia"], help="레이저 흡수 위치: top=칩 상면(UV), ib=칩/솔더 계면(NIR 전면), ia=유리/솔더 계면(NIR 후면)")
p.add_argument("--inverse_abs", action="store_true", help="흡수 열유속 배율(흡수율)을 학습 변수로 추정 (초기값 0.5배)")
p.add_argument("--data_w", type=float, default=100.0, help="역문제 센서 데이터 손실 가중치")
p.add_argument("--param_warmup", type=int, default=0, help="처음 N회는 추정 변수(R_c, 흡수율)를 고정하고 온도장만 학습")
p.add_argument("--glass_split", type=float, default=0.0, help="유리층을 두 서브도메인으로 나눌 경계 위치 [µm, 바닥 기준] (0이면 분할 안 함)")
p.add_argument("--adapt", action="store_true", help="손실 항 가중치 자동 조정 (기울기 크기 균형)")
p.add_argument("--tag", default="run")
p.add_argument("--out", default="results")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)

# ---------------- 무차원화 ----------------
L = G.LAYERS
H = sum(l[1] for l in L)                  # 전체 두께 [m]
T_REF = G.T_ON                            # 가열 구간만 해석 [s]
DT_REF = 300.0                            # 온도 스케일 [K]
LXs = G.LX / H
ya = L[0][1] / H; yb = (L[0][1] + L[1][1]) / H
k = [l[2] for l in L]
alpha = [l[2] / (l[3] * l[4]) for l in L]
Fo = [al * T_REF / H**2 for al in alpha]  # 층별 Fourier 수
q_star = a.q * H / (k[2] * DT_REF)
w_star = G.BEAM_W / H
rc_star_true = a.rc * k[1] / H            # 계면 온도 점프 계수
yg = a.glass_split * 1e-6 / H if a.glass_split > 0 else 0.0
if yg > 0:   # 넷 0 = 유리 상부, 넷 3 = 유리 하부
    bounds = [(yg, ya), (ya, yb), (yb, 1.0), (0.0, yg)]
else:
    bounds = [(0.0, ya), (ya, yb), (yb, 1.0)]
MAT = [0, 1, 2, 0][:len(bounds)]
BOT = 3 if yg > 0 else 0
FSC = 1.0 if a.no_norm else k[2] * q_star   # 열유속 잔차 스케일 (입사 열유속 기준)

def theta_p(X):
    """상면 열유속 q*·f(x)를 받는 반무한체(칩 물성)의 1D 해: ∂θ_p/∂y*|_top = q* f(x), θ_p(t=0)=0"""
    tt = X[:, 2:3].clamp_min(1e-8); xi = (1.0 - X[:, 1:2]).clamp_min(0)
    s4 = 2 * torch.sqrt(Fo[2] * tt)
    S = s4 / np.sqrt(np.pi) * torch.exp(-(xi / s4) ** 2) - xi * torch.special.erfc(xi / s4)
    return q_star * torch.exp(-2 * X[:, 0:1] ** 2 / w_star**2) * S

class MLP(nn.Module):
    def __init__(s, lo, hi, sim=False, part=False):
        super().__init__()
        s.part = part
        s.lo = torch.tensor(lo, device=dev); s.hi = torch.tensor(hi, device=dev)
        s.sim = sim
        layers, d = [], 3 + (2 if sim else 0)
        for _ in range(a.depth):
            layers += [nn.Linear(d, a.width), nn.Tanh()]; d = a.width
        layers += [nn.Linear(d, 1)]
        s.net = nn.Sequential(*layers)
    def forward(s, X):
        Z = 2 * (X - s.lo) / (s.hi - s.lo) - 1
        tt = X[:, 2:3]
        if s.sim:   # 반무한체 열침투 상사변수 η = (y_a − y*)/(2√(Fo_glass·t*))
            eta = (ya - X[:, 1:2]).clamp_min(0) / (2 * torch.sqrt(Fo[0] * tt.clamp_min(1e-4)))
            Z = torch.cat([Z, torch.special.erfc(eta), torch.exp(-eta**2)], 1)
        f = torch.sqrt(tt.clamp_min(1e-6)) if a.ansatz == "sqrt" else tt
        out = f * s.net(Z)               # t*=0에서 θ=0 (초기조건 하드 제약)
        return out + theta_p(X) if s.part else out

def make_nets():
    if a.mode == "dd":
        return nn.ModuleList([MLP([0, lo, 0], [LXs, hi, 1], sim=(a.simfeat and i == 0), part=(a.particular and i == 2)) for i, (lo, hi) in enumerate(bounds)]).to(dev)
    return nn.ModuleList([MLP([0, 0, 0], [LXs, 1, 1])]).to(dev)

nets = make_nets()
log_rc = nn.Parameter(torch.tensor(np.log(rc_star_true * 0.1 if a.inverse else rc_star_true),
                                   dtype=torch.float32, device=dev))
log_A = nn.Parameter(torch.tensor(np.log(0.5 if a.inverse_abs else 1.0), dtype=torch.float32, device=dev))
params = list(nets.parameters()) + ([log_rc] if a.inverse else []) + ([log_A] if a.inverse_abs else [])
opt = torch.optim.Adam([{"params": list(nets.parameters())}] + ([{"params": [log_rc], "lr": a.rc_lr}] if a.inverse else [])
                       + ([{"params": [log_A], "lr": a.rc_lr}] if a.inverse_abs else []), lr=a.lr)
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(0.05) ** (1 / max(a.iters, 1)))

def net_for(i):
    return nets[i] if a.mode == "dd" else nets[0]

def grad(u, X):
    return torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]

def rnd(n, xr, yr, tr):
    U = torch.rand(n, 3, device=dev)
    lo = torch.tensor([xr[0], yr[0], tr[0]], device=dev)
    hi = torch.tensor([xr[1], yr[1], tr[1]], device=dev)
    return (lo + U * (hi - lo)).requires_grad_(True)

def sample():
    S = {}
    S["pde"] = [rnd(a.n_pde, (0, LXs), b, (0, 1)) for b in bounds]
    if not a.no_norm:   # 열 침투 영역(유리 상부)에 점을 더 배치
        S["pde"][0] = torch.cat([S["pde"][0], rnd(a.n_pde, (0, LXs), (ya - 0.45, ya), (0, 1))]).detach().requires_grad_(True)
    S["top"] = rnd(a.n_bc, (0, LXs), (1, 1), (0, 1))
    S["bot"] = rnd(a.n_bc, (0, LXs), (0, 0), (0, 1))
    S["side"] = [rnd(a.n_bc // 2, (xs, xs), b, (0, 1)) for b in bounds for xs in (0, LXs)]
    S["ia"] = rnd(a.n_bc, (0, LXs), (ya, ya), (0, 1))
    S["ib"] = rnd(a.n_bc, (0, LXs), (yb, yb), (0, 1))
    if yg > 0: S["ig"] = rnd(a.n_bc, (0, LXs), (yg, yg), (0, 1))
    return S

CAUSAL_W = [1.0]
# 전역 에너지 수지: Σ (ρc_i/ρc_3) ∫ ∂θ/∂t* dA* = Fo_3 [ q*∫f dx* − (k_1/k_3) ∫ ∂θ_1/∂y*|_{y*=0} dx* ]
RC = [l[3] * l[4] for l in L]
NQX, NQY, NQT = 20, 16, 6
def energy_res():
    tt = 0.05 + 0.95 * torch.rand(NQT, device=dev)
    xq = (torch.arange(NQX, device=dev) + 0.5) / NQX * LXs
    lhs = torch.zeros(NQT, device=dev)
    for i, (lo, hi) in enumerate(bounds):
        yq = lo + (torch.arange(NQY, device=dev) + 0.5) / NQY * (hi - lo)
        TT_, YY_, XX_ = torch.meshgrid(tt, yq, xq, indexing="ij")
        X = torch.stack([XX_.reshape(-1), YY_.reshape(-1), TT_.reshape(-1)], 1).requires_grad_(True)
        th_t = grad(net_for(i)(X), X)[:, 2].reshape(NQT, -1)
        lhs = lhs + RC[MAT[i]] / RC[2] * th_t.mean(1) * LXs * (hi - lo)
    TT_, XX_ = torch.meshgrid(tt, xq, indexing="ij")
    Xb = torch.stack([XX_.reshape(-1), torch.zeros(XX_.numel(), device=dev), TT_.reshape(-1)], 1).requires_grad_(True)
    leak = grad(net_for(BOT)(Xb), Xb)[:, 1].reshape(NQT, -1).mean(1) * LXs
    xf = torch.linspace(0, LXs, 2001, device=dev)
    Fin = torch.trapz(torch.exp(-2 * xf**2 / w_star**2), xf)
    rhs = Fo[2] * (torch.exp(log_A) * q_star * Fin - k[0] / k[2] * leak)
    scale = Fo[2] * q_star * Fin
    return (((lhs - rhs) / scale) ** 2).mean()

def layer_of(y):
    l = torch.where(y < ya, 0, torch.where(y < yb, 1, 2))
    return torch.where(y < yg, 3, l) if yg > 0 else l

# ---------------- 센서 데이터 (역문제 / 데이터 전용 기준선) ----------------
ref = G.solve_fd(a.q, a.rc, verbose=False, src=a.src)
sens = G.make_sensors(ref, noise_levels=(a.noise,), seed=a.seed)[a.noise]
tmask = sens["t"] <= T_REF + 1e-12
ts = sens["t"][tmask] / T_REF
xs_, ys_ = sens["xs"] / H, sens["ys"] / H
TT, XX = np.meshgrid(ts, xs_, indexing="ij"); _, YY = np.meshgrid(ts, ys_, indexing="ij")
Xd = torch.tensor(np.stack([XX.ravel(), YY.ravel(), TT.ravel()], 1), dtype=torch.float32, device=dev)
Td = torch.tensor(((sens["T"][tmask] - G.T0) / DT_REF).ravel()[:, None], dtype=torch.float32, device=dev)

def predict(X):
    if a.mode == "dd":
        out = torch.zeros(X.shape[0], 1, device=dev)
        lid = layer_of(X[:, 1])
        for i in range(len(bounds)):
            m = lid == i
            if m.any(): out[m] = nets[i](X[m])
        return out
    return nets[0](X)

def loss_fn(S):
    rc = torch.exp(log_rc)
    Ls = {}
    if a.mode == "data":
        Ls["data"] = ((predict(Xd) - Td) ** 2).mean()
        return sum(Ls.values()), Ls
    pde = 0
    NB = 16; binL = torch.zeros(NB, device=dev); binN = torch.zeros(NB, device=dev)
    for i, X in enumerate(S["pde"]):
        if a.mode == "single":
            lid = layer_of(X[:, 1:2].detach())
            Fo_i = torch.tensor(Fo, device=dev)[lid.squeeze(1)][:, None]
        else:
            Fo_i = Fo[MAT[i]]
        u = net_for(i)(X); g = grad(u, X)
        uxx = grad(g[:, 0:1], X)[:, 0:1]; uyy = grad(g[:, 1:2], X)[:, 1:2]
        r = g[:, 2:3] - Fo_i * (uxx + uyy)
        wgt = a.glass_w if (MAT[i] == 0 and a.mode == "dd" and not a.no_norm) else 1.0
        if a.causal > 0:
            b = (X[:, 2].detach() * NB).long().clamp(0, NB - 1)
            binL = binL.index_add(0, b, wgt * r[:, 0] ** 2 / X.shape[0])
        else:
            pde = pde + wgt * (r ** 2).mean()
    X = S["top"]; u = net_for(2)(X); g = grad(u, X)
    qtop = torch.exp(log_A) * q_star * torch.exp(-2 * X[:, 0:1] ** 2 / w_star**2) if a.src == "top" else 0.0
    rt = (g[:, 1:2] - qtop) ** 2 / (1 if a.no_norm else q_star**2) * a.flux_w
    if a.causal > 0:
        b = (X[:, 2].detach() * NB).long().clamp(0, NB - 1)
        binL = binL.index_add(0, b, rt[:, 0] / X.shape[0])
        cw = torch.exp(-a.causal * torch.cumsum(torch.cat([torch.zeros(1, device=dev), binL[:-1]]), 0)).detach()
        CAUSAL_W[0] = cw.min().item()
        Ls["pde"] = (cw * binL).sum()
        Ls["top"] = torch.zeros((), device=dev)
    else:
        Ls["pde"] = pde
        Ls["top"] = rt.mean()
    Ls["bot"] = (net_for(BOT)(S["bot"]) ** 2).mean() * (1 if a.no_norm else 100)
    side = 0
    for j, X in enumerate(S["side"]):
        side = side + (grad(net_for(j // 2)(X), X)[:, 0:1] ** 2).mean()
    Ls["side"] = side
    if a.mode == "dd":
        # 계면 흡수 열원: k_아래 ∂θ/∂y − k_위 ∂θ/∂y = k_3 · A · q* · f(x)
        def qsrc(X, here):
            if a.src != here: return 0.0
            return k[2] * torch.exp(log_A) * q_star * torch.exp(-2 * X[:, 0:1] ** 2 / w_star**2)
        X = S["ia"]; u0, u1 = nets[0](X), nets[1](X); g0, g1 = grad(u0, X), grad(u1, X)
        Ls["ia"] = ((u0 - u1) ** 2).mean() * 100 + a.flux_w * (((k[0] * g0[:, 1:2] - k[1] * g1[:, 1:2] - qsrc(X, "ia")) / FSC) ** 2).mean()
        if yg > 0:   # 유리 내부 분할 경계: 온도·열유속 연속
            X = S["ig"]; u3, u0 = nets[3](X), nets[0](X); g3, g0 = grad(u3, X), grad(u0, X)
            Ls["ig"] = ((u3 - u0) ** 2).mean() * 100 + a.flux_w * (((k[0] * (g3[:, 1:2] - g0[:, 1:2])) / FSC) ** 2).mean()
        X = S["ib"]; u1, u2 = nets[1](X), nets[2](X); g1, g2 = grad(u1, X), grad(u2, X)
        # 열저항을 지나는 열유속 = 칩 쪽 열유속 (열원은 솔더 쪽에 있음)
        Ls["ib"] = ((u2 - u1 - rc * (k[2] / k[1]) * g2[:, 1:2]) ** 2).mean() * 100 + a.flux_w * (((k[1] * g1[:, 1:2] - k[2] * g2[:, 1:2] - qsrc(X, "ib")) / FSC) ** 2).mean()
    if a.energy_w > 0 and a.mode != "data":
        Ls["energy"] = a.energy_w * energy_res()
    if a.inverse or a.inverse_abs:
        Ls["data"] = ((predict(Xd) - Td) ** 2).mean() * a.data_w
    if a.adapt:
        return sum(LAM.get(kk, 1.0) * v for kk, v in Ls.items()), Ls
    return sum(Ls.values()), Ls

# ---------------- 학습 ----------------
LAM = {}
def update_lam(Ls):
    """각 손실 항의 기울기 크기를 PDE 항과 맞추도록 가중치 갱신 (이동평균 0.9)"""
    W = [pp for pp in nets.parameters()]
    gn = {}
    for kk, v in Ls.items():
        g = torch.autograd.grad(v, W, retain_graph=True, allow_unused=True)
        gn[kk] = torch.sqrt(sum((gg ** 2).sum() for gg in g if gg is not None)).item() + 1e-12
    ref_g = max(gn.values())
    for kk in gn:
        new = ref_g / gn[kk]
        LAM[kk] = 0.9 * LAM.get(kk, 1.0) + 0.1 * min(new, 1e3)
hist = []
S = sample(); t0 = time.time()
for it in range(1, a.iters + 1):
    if not a.no_resample and it % 200 == 0: S = sample()
    opt.zero_grad(); loss, Ls = loss_fn(S)
    if a.adapt and it % 100 == 0: update_lam(Ls)
    loss.backward()
    if it <= a.param_warmup:
        for pp in (log_rc, log_A):
            pp.grad = None
    opt.step(); sched.step()
    if it % 100 == 0 or it == 1:
        rec = {"it": it, "loss": loss.item(), **{kk: v.item() for kk, v in Ls.items()},
               "rc_star": torch.exp(log_rc).item(), "A_scale": torch.exp(log_A).item(), "time": time.time() - t0, "causal_wmin": CAUSAL_W[0], **({"lam": dict(LAM)} if a.adapt else {})}
        hist.append(rec)
        if it % 500 == 0 or it == 1:
            print(f"[{a.tag}] it {it} loss {loss.item():.3e} rc* {rec['rc_star']:.3f} ({rec['time']:.0f}s)", flush=True)
if a.lbfgs > 0:
    S = sample()
    lb = torch.optim.LBFGS(params, lr=1.0, max_iter=a.lbfgs, history_size=50, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(); l, _ = loss_fn(S); l.backward(); return l
    lb.step(closure)
    l, Ls = loss_fn(S)
    hist.append({"it": a.iters + a.lbfgs, "loss": l.item(), **{kk: v.item() for kk, v in Ls.items()},
                 "rc_star": torch.exp(log_rc).item(), "time": time.time() - t0})
    print(f"[{a.tag}] after L-BFGS loss {l.item():.3e} ({time.time()-t0:.0f}s)", flush=True)
train_time = time.time() - t0

# ---------------- FD 기준해와 비교 ----------------
x, y, t = ref["x"], ref["y"], ref["t"]
sel = np.where(t <= T_REF + 1e-12)[0]
Yg, Xg = np.meshgrid(y / H, x / H, indexing="ij")
preds, errs, maxe = [], [], []
t1 = time.time()
with torch.no_grad():
    for n in sel:
        X = torch.tensor(np.stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, t[n] / T_REF)], 1),
                         dtype=torch.float32, device=dev)
        Tp = predict(X).cpu().numpy().reshape(Xg.shape) * DT_REF + G.T0
        preds.append(Tp)
infer_time = time.time() - t1
preds = np.array(preds); Tref = ref["T"][sel]
rise = Tref - G.T0
rel_l2 = float(np.linalg.norm(preds[1:] - Tref[1:]) / np.linalg.norm(rise[1:]))
max_abs = float(np.abs(preds - Tref).max())
solder = ref["mat"] == 1
peak_ref = float(Tref[-1][solder].max()); peak_pinn = float(preds[-1][solder].max())
res = dict(tag=a.tag, mode=a.mode, ansatz=a.ansatz, simfeat=a.simfeat, causal=a.causal, particular=a.particular, energy_w=a.energy_w, adapt=a.adapt, iters=a.iters, resample=not a.no_resample, norm=not a.no_norm,
           inverse=a.inverse, noise=a.noise, rel_l2=rel_l2, max_abs_err_K=max_abs,
           peak_solder_ref=peak_ref, peak_solder_pinn=peak_pinn,
           rc_true=a.rc, rc_est=float(torch.exp(log_rc).item() * H / k[1]), src=a.src,
           A_scale_est=float(torch.exp(log_A).item()), inverse_abs=a.inverse_abs,
           train_time_s=train_time, infer_time_s=infer_time, device=dev,
           n_params=sum(pp.numel() for pp in nets.parameters()), Fo=Fo)
print(json.dumps(res, indent=1))
json.dump({"result": res, "history": hist}, open(f"{a.out}/{a.tag}.json", "w"))
np.savez_compressed(f"{a.out}/{a.tag}_pred.npz", pred=preds, ref=Tref, t=t[sel], x=x, y=y)

