"""Analytic verification of the FD reference solver (Appendix A).

V1  Transient: homogeneous glass slab, uniform surface flux q.
    Semi-infinite solution (valid while the penetration depth is below the slab
    thickness):  T - T0 = (2q/k) [ sqrt(a t/pi) exp(-z^2/4at) - (z/2) erfc(z/(2 sqrt(a t))) ]
V2  Steady state: the real three-layer stack with contact resistance R_c,
    uniform flux, bottom at T0:  T_top - T0 = q (sum t_i/k_i + R_c), jump = q R_c.
V3  Energy balance of the nominal LAB case: stored energy / absorbed energy.
"""
import json
import numpy as np
from scipy.special import erfc
import generate_lab_data as G

out = {}
q = 1e6  # W/m2, uniform

# ---- V1: homogeneous glass, transient ----
orig = list(G.LAYERS); hc = G.H_CONV
G.LAYERS = [("glass", l[1], *orig[0][2:]) for l in orig]
G.H_CONV = 0.0
r = G.solve_fd(q, r_contact=0.0, verbose=False, profile=lambda x: np.full_like(x, q))
k, rho, cp = orig[0][2:]; al = k / (rho * cp)
Htot = sum(l[1] for l in orig)
z = Htot - r["y"]                       # depth below the heated surface
v1 = []
for n in (5, 10, 20):                   # 0.25, 0.5, 1.0 ms
    t = r["t"][n]
    Tfd = r["T"][n][:, 0]
    Tan = G.T0 + 2 * q / k * (np.sqrt(al * t / np.pi) * np.exp(-z**2 / (4 * al * t)) - z / 2 * erfc(z / (2 * np.sqrt(al * t))))
    # FD stores cell centres; the top cell centre is DY/2 below the surface
    v1.append(dict(t_ms=t * 1e3, surface_fd=float(Tfd[-1]), surface_an=float(Tan[-1]),
                   max_rel_err=float(np.abs(Tfd - Tan).max() / (Tan.max() - G.T0)),
                   penetration_um=float(2 * np.sqrt(al * t) * 1e6)))
out["V1_transient_homogeneous"] = v1

# ---- V2: three layers with R_c, steady state ----
G.LAYERS = orig; G.H_CONV = 0.0
T_ON, T_END, DT, SE = G.T_ON, G.T_END, G.DT, G.SAVE_EVERY
G.T_ON = G.T_END = 0.2; G.DT = 1e-3; G.SAVE_EVERY = 200
v2 = []
for rc in (0.0, 1e-6, 1e-5):
    r = G.solve_fd(q, r_contact=rc, verbose=False, profile=lambda x: np.full_like(x, q))
    Tend = r["T"][-1][:, 0]; j = r["j_interface"]
    dy = r["y"][1] - r["y"][0]
    # analytic values at the cell centres of the top cell and across the interface
    R_tot = sum(l[1] / l[2] for l in orig) + rc
    top_an = G.T0 + q * (R_tot - (dy / 2) / orig[2][2])
    jump_fd = Tend[j + 1] - Tend[j] - q * (dy / 2 / orig[1][2] + dy / 2 / orig[2][2])
    v2.append(dict(R_c=rc, top_fd=float(Tend[-1]), top_an=float(top_an),
                   rel_err=float(abs(Tend[-1] - top_an) / (top_an - G.T0)),
                   jump_fd=float(jump_fd), jump_an=float(q * rc)))
out["V2_steady_three_layer"] = v2
G.T_ON, G.T_END, G.DT, G.SAVE_EVERY = T_ON, T_END, DT, SE; G.H_CONV = hc

# ---- V3: energy balance, nominal case ----
r = G.solve_fd(8e7, 1e-6, verbose=False)
RC = np.array([l[3] * l[4] for l in G.LAYERS])
dA = (r["x"][1] - r["x"][0]) * (r["y"][1] - r["y"][0])
f = np.exp(-2 * r["x"]**2 / G.BEAM_W**2) * 8e7
v3 = []
for n in (5, 10, 15, 20):
    E = (RC[r["mat"]][:, None] * (r["T"][n] - G.T0)).sum() * dA
    Q = f.sum() * (r["x"][1] - r["x"][0]) * r["t"][n]
    v3.append(dict(t_ms=r["t"][n] * 1e3, stored_over_absorbed=float(E / Q)))
out["V3_energy_balance"] = v3

json.dump(out, open("results/fd_analytic_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
