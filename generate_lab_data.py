"""
마이크로 LED 레이저 보조 본딩(LAB) PINN 리포트용 데이터 생성 스크립트

만드는 데이터 3종
  1) fd_reference_P{출력}.npz : 유한체적(FD) 기준해 온도장  -> PINN 정확도 검증용 (그림 3, 4, 6, 7)
  2) sensors_noise{n}.npz     : 희소 센서 온도 + 노이즈      -> 역문제(R_c 추정)용 (그림 9, 표 6)
  3) collocation.pt (선택)    : PINN 학습용 콜로케이션 점    -> GPU에서 바로 사용

실행
  python generate_lab_data.py            # 기준해 + 센서 데이터 (CPU, numpy/scipy만 필요)
  python generate_lab_data.py --colloc   # 콜로케이션 점까지 (PyTorch 필요, GPU 있으면 GPU 사용)

주의: 물성값은 대략적인 문헌값입니다. 보고서에는 출처를 확인한 값으로 바꿔 쓰세요(표 1).
"""
import argparse
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------------------
# 1. 형상과 물성 (아래에서 위로: 기판 -> 솔더 범프 -> GaN 칩)
# ---------------------------------------------------------------------------
UM = 1e-6
LAYERS = [
    # name,       두께[m],   k[W/mK], rho[kg/m3], cp[J/kgK]   (대략값, 확인 필요)
    ("glass",     50 * UM,   1.1,     2500,       840),
    ("solder",     5 * UM,   57.0,    7400,       230),
    ("GaN",        6 * UM,   130.0,   6150,       490),
]
LX = 30 * UM          # 해석 폭 (x=0은 대칭면, 절반만 해석)
DX = DY = 0.5 * UM    # 격자 크기

T0 = 25.0             # 초기·바닥 온도 [°C]
H_CONV = 10.0         # 상면 대류 계수 [W/m2K]
BEAM_W = 10 * UM      # 가우시안 빔 반경 (1/e^2)
T_ON = 1.0e-3         # 레이저 조사 시간 [s]
T_END = 2.0e-3        # 해석 종료 시간 [s]
DT = 10e-6            # 시간 간격 [s]
SAVE_EVERY = 5        # 저장 간격 (스텝 수)

# 본딩 온도창 (예: SnAg 계열 용융 ~221°C, 손상 상한은 가정값)
T_BOND_MIN, T_BOND_MAX = 221.0, 350.0


def build_grid():
    ys, mat = [], []
    for i, (_, th, *_r) in enumerate(LAYERS):
        n = int(round(th / DY))
        mat += [i] * n
    ny, nx = len(mat), int(round(LX / DX))
    x = (np.arange(nx) + 0.5) * DX
    y = (np.arange(ny) + 0.5) * DY
    mat = np.array(mat)
    k = np.array([LAYERS[m][2] for m in mat])
    rc = np.array([LAYERS[m][3] * LAYERS[m][4] for m in mat])  # rho*cp
    return x, y, mat, k, rc


def solder_chip_interface(mat):
    """솔더(1) 바로 위가 GaN(2)인 행 번호 j (j와 j+1 사이가 계면)."""
    for j in range(len(mat) - 1):
        if mat[j] == 1 and mat[j + 1] == 2:
            return j
    raise ValueError("interface not found")


def solve_fd(q_peak, r_contact=1e-6, verbose=True, profile=None, src="top"):
    """
    2D 과도 열전도, 셀 중심 유한체적 + 음해법(backward Euler).
    q_peak   : 상면 가우시안 열유속 최대값 [W/m2]
    r_contact: 솔더/칩 계면 열저항 [m2K/W]
    src      : 흡수 위치 (파장-재료 조합에 따라 결정)
               "top" = 칩 상면 흡수 (예: UV, GaN 밴드갭 위)
               "ib"  = 솔더 상면, 칩/솔더 계면의 솔더 쪽 (예: NIR 전면 조사, GaN 투과)
               "ia"  = 솔더 하면, 유리/솔더 계면 (예: NIR 후면 조사, 유리 투과)
    q_peak는 흡수된 열유속 최대값(입사 × 흡수율)
    """
    x, y, mat, k, rc = build_grid()
    nx, ny = len(x), len(y)
    N = nx * ny
    idx = lambda j, i: j * nx + i
    j_if = solder_chip_interface(mat)

    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    cap = np.repeat(rc, nx) * DX * DY / DT     # 열용량/dt (단위 깊이당)
    b_const = np.zeros(N)                       # 바닥 고정온도, 상면 대류 기여

    for j in range(ny):
        for i in range(nx):
            p = idx(j, i)
            # x 방향 (같은 층, 측면은 단열)
            for di in (-1, 1):
                ii = i + di
                if 0 <= ii < nx:
                    g = k[j] * DY / DX
                    rows.append(p); cols.append(idx(j, ii)); vals.append(-g)
                    diag[p] += g
            # y 방향 (조화평균 + 계면 열저항)
            for dj in (-1, 1):
                jj = j + dj
                if 0 <= jj < ny:
                    r = DY / (2 * k[j]) + DY / (2 * k[jj])
                    if {j, jj} == {j_if, j_if + 1}:
                        r += r_contact
                    g = DX / r
                    rows.append(p); cols.append(idx(jj, i)); vals.append(-g)
                    diag[p] += g
            if j == 0:                      # 바닥: 고정온도 T0 (반 셀 거리)
                g = k[j] * DX / (DY / 2)
                diag[p] += g
                b_const[p] += g * T0
            if j == ny - 1:                 # 상면: 대류
                diag[p] += H_CONV * DX
                b_const[p] += H_CONV * DX * T0

    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N)) + sp.diags(diag + cap)
    solve = spla.factorized(A.tocsc())

    flux = profile(x) if profile is not None else q_peak * np.exp(-2 * x**2 / BEAM_W**2)
    q_top = flux * DX   # 상면 셀 입열 [W/m]
    j_src = {"top": ny - 1, "ib": j_if, "ia": int(np.where(mat == 1)[0][0])}[src]
    top = slice(idx(j_src, 0), idx(j_src, 0) + nx)

    T = np.full(N, T0)
    n_steps = int(round(T_END / DT))
    t_save, T_save = [0.0], [T.reshape(ny, nx).copy()]
    for n in range(1, n_steps + 1):
        t = n * DT
        b = cap * T + b_const
        if t <= T_ON + 1e-12:
            b[top] += q_top
        T = solve(b)
        if n % SAVE_EVERY == 0:
            t_save.append(t); T_save.append(T.reshape(ny, nx).copy())

    T_save = np.array(T_save)
    if verbose:
        bump = T_save[:, mat == 1, :]
        print(f"  q_peak={q_peak:.2e} W/m2 | 최고 {T_save.max():.1f}°C | "
              f"솔더 최고 {bump.max():.1f}°C | 저장 {T_save.shape}")
    return dict(x=x, y=y, t=np.array(t_save), T=T_save, mat=mat,
                q_peak=q_peak, r_contact=r_contact, j_interface=j_if)


def make_sensors(ref, n_sensors=12, noise_levels=(0.0, 0.01, 0.03, 0.05), seed=0):
    """칩 상면과 기판 하부의 소수 위치에서 온도 이력을 뽑고 노이즈를 더함 (역문제용)."""
    rng = np.random.default_rng(seed)
    x, y, t, T = ref["x"], ref["y"], ref["t"], ref["T"]
    ny = len(y)
    ix = np.linspace(0, len(x) - 1, n_sensors // 2).astype(int)
    jy = np.array([ny - 1] * len(ix) + [len(y) // 4] * len(ix))  # 상면 + 기판 내부
    ix = np.concatenate([ix, ix])
    clean = T[:, jy, ix]                         # (Nt, n_sensors)
    out = {}
    for nl in noise_levels:
        noisy = clean + nl * (clean - T0).max() * rng.standard_normal(clean.shape)
        out[nl] = dict(xs=x[ix], ys=y[jy], t=t, T=noisy, T_clean=clean,
                       noise=nl, r_contact_true=ref["r_contact"])
    return out


def make_collocation(n_pde=50_000, n_bc=4_000, n_ic=4_000, n_if=4_000, seed=0):
    """PINN 학습용 콜로케이션 점. PyTorch 텐서로 GPU(없으면 CPU)에 바로 올림."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device = {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    g = torch.Generator(device="cpu").manual_seed(seed)
    H = sum(l[1] for l in LAYERS)
    y_if = LAYERS[0][1] + LAYERS[1][1]
    r = lambda n: torch.rand(n, 1, generator=g)
    pts = {
        "pde": torch.cat([r(n_pde) * LX, r(n_pde) * H, r(n_pde) * T_END], 1),
        "top": torch.cat([r(n_bc) * LX, torch.full((n_bc, 1), H), r(n_bc) * T_END], 1),
        "bottom": torch.cat([r(n_bc) * LX, torch.zeros(n_bc, 1), r(n_bc) * T_END], 1),
        "ic": torch.cat([r(n_ic) * LX, r(n_ic) * H, torch.zeros(n_ic, 1)], 1),
        "interface": torch.cat([r(n_if) * LX, torch.full((n_if, 1), y_if), r(n_if) * T_END], 1),
    }
    return {k: v.to(dev) for k, v in pts.items()}, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--powers", type=float, nargs="+", default=[6e7, 8e7, 1e8],
                    help="상면 열유속 최대값 목록 [W/m2] (매개변수 연구용)")
    ap.add_argument("--rc", type=float, default=1e-6, help="계면 열저항 참값 [m2K/W]")
    ap.add_argument("--colloc", action="store_true", help="콜로케이션 점 생성 (PyTorch 필요)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("[1] FD 기준해 생성")
    refs = []
    for q in a.powers:
        ref = solve_fd(q, a.rc)
        np.savez_compressed(os.path.join(a.out, f"fd_reference_P{q:.0e}.npz"), **ref)
        refs.append(ref)

    print("[2] 역문제용 센서 데이터 (가운데 출력 기준)")
    for nl, d in make_sensors(refs[len(refs) // 2]).items():
        np.savez_compressed(os.path.join(a.out, f"sensors_noise{int(nl*100)}pct.npz"), **d)
    print(f"  노이즈 0/1/3/5% 저장, 계면 열저항 참값 R_c = {a.rc:.1e} m2K/W")

    if a.colloc:
        print("[3] 콜로케이션 점 생성")
        import torch
        pts, dev = make_collocation()
        torch.save({k: v.cpu() for k, v in pts.items()}, os.path.join(a.out, "collocation.pt"))
        print("  " + ", ".join(f"{k}={tuple(v.shape)}" for k, v in pts.items()))

    print(f"완료 -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
