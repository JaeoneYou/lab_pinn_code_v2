"""보고서 그림 생성 (results/ 의 결과를 읽어 figs/ 에 PNG 저장)"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, FancyBboxPatch
import generate_lab_data as G

os.makedirs("figs", exist_ok=True)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"   # categorical slots (fixed order)
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
SEQ = LinearSegmentedColormap.from_list("seq_orange", ["#fff4ec", "#f9b48a", "#f47230", "#a8400c", "#5a1f04"])
DIV = LinearSegmentedColormap.from_list("div", [C1, "#d9d9d9", "#ec4647"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
def _tag(t, ext):
    for c in (t, t + "_s0"):
        if os.path.exists(f"results/{c}{ext}"): return c
    return t
R = lambda t: json.load(open(f"results/{_tag(t, '.json')}.json"))
P = lambda t: np.load(f"results/{_tag(t, '_pred.npz')}_pred.npz")

# ---------- Fig 1: schematic ----------
fig, ax = plt.subplots(figsize=(6.2, 2.9)); ax.grid(False)
H = 61
layers = [(0, 50, "Glass backplane (50 µm)\nk = 1.1 W/m·K", "#dbe9fa"),
          (50, 5, "Solder bonding layer (5 µm), k = 57", "#cfd2d6"),
          (55, 6, "GaN chip (6 µm), k = 130", "#c9ecdf")]
for y0, h, lab, col in layers:
    ax.add_patch(Rectangle((0, y0), 30, h, fc=col, ec="white", lw=1.5))
    ax.text(31, y0 + h / 2, lab, va="center", fontsize=8, color=TXT)
xs = np.linspace(0, 30, 200)
ax.fill_between(xs, 63, 63 + 9 * np.exp(-2 * xs**2 / 100), color=C2, alpha=0.35, lw=0)
ax.plot(xs, 63 + 9 * np.exp(-2 * xs**2 / 100), color=C2)
ax.text(11, 71, "Gaussian laser flux q(x), w = 10 µm, t_on = 1 ms", fontsize=8, color=TXT)
ax.add_patch(Rectangle((0, 50), 15, 5, fill=False, ec=TXT, lw=1.2, ls="--"))
ax.text(1, 46.5, "bonding region (x ≤ 15 µm)", fontsize=7, color=TXT)
ax.text(31, 47.5, "contact resistance R_c at y = 55 µm", fontsize=7, color=TXT2)
ax.text(-1, -4, "T = T₀ (25 °C)", fontsize=7, color=TXT2)
ax.text(-1.2, 25, "symmetry\n∂T/∂x = 0", fontsize=7, color=TXT2, ha="right", va="center")
ax.set_xlim(-6, 62); ax.set_ylim(-7, 78); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
ax.spines["left"].set_bounds(0, 61); ax.spines["bottom"].set_bounds(0, 30); ax.set_xticks([0, 10, 20, 30])
fig.savefig("figs/fig1_schematic.png"); plt.close(fig)

# ---------- Fig 2: workflow ----------
fig, ax = plt.subplots(figsize=(6.6, 2.3)); ax.axis("off")
boxes = [("FD solver\n(finite volume,\nbackward Euler)", C1), ("Reference fields\n+ sparse sensor\ndata (noise)", C1),
         ("DD-PINN\n3 subnetworks,\nflux-scaled loss", C2), ("Validation\nvs FD, baselines,\nablation, seeds", C3),
         ("Process window,\nSobol sensitivity,\nR_c identification", C4)]
for i, (t, c) in enumerate(boxes):
    x0 = i * 1.32
    ax.add_patch(FancyBboxPatch((x0, 0), 1.1, 1, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=c, lw=1.6))
    ax.text(x0 + 0.55, 0.5, t, ha="center", va="center", fontsize=7.5, color=TXT)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x0 + 1.31, 0.5), xytext=(x0 + 1.12, 0.5), arrowprops=dict(arrowstyle="->", color=TXT2))
ax.text(2.0 * 1.32 + 0.55, -0.22, "forward: physics only · inverse: physics + sensors, R_c trainable", ha="center", fontsize=7, color=TXT2)
ax.set_xlim(-0.05, 6.5); ax.set_ylim(-0.35, 1.05)
fig.savefig("figs/fig2_workflow.png"); plt.close(fig)

# ---------- Fig 3: fields PINN vs FD ----------
d = P("proposed_s0"); x = d["x"] * 1e6; y = d["y"] * 1e6; t = d["t"]
idx = [int(np.argmin(abs(t - tt))) for tt in (0.25e-3, 1.0e-3)]
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, sharey=True)
vmax = d["ref"][-1].max()
for r, n in enumerate(idx):
    for c, (Z, title) in enumerate([(d["ref"][n], "FD reference"), (d["pred"][n], "DD-PINN"),
                                     (d["pred"][n] - d["ref"][n], "PINN − FD")]):
        a = axs[r, c]; a.grid(False)
        if c < 2:
            im = a.pcolormesh(x, y, Z, cmap=SEQ, vmin=25, vmax=vmax, shading="auto")
        else:
            lim = np.abs(d["pred"][idx] - d["ref"][idx]).max()
            im2 = a.pcolormesh(x, y, Z, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), shading="auto")
        for yy in (50, 55): a.axhline(yy, color="white", lw=0.6, ls=":")
        a.set_title(f"{title}, t = {t[n]*1e3:.2f} ms", fontsize=8)
        if c == 0: a.set_ylabel("y (µm)")
        if r == 1: a.set_xlabel("x (µm)")
fig.colorbar(im, ax=axs[:, :2], label="T (°C)", shrink=0.85)
fig.colorbar(im2, ax=axs[:, 2], label="Error (K)", shrink=0.85)
fig.savefig("figs/fig3_fields.png"); plt.close(fig)

# ---------- Fig 4: temperature history at solder centre ----------
fig, ax = plt.subplots(figsize=(6.4, 3.0))
sol = np.where(G.build_grid()[2] == 1)[0]; jc = sol[len(sol) // 2]
d0 = P("proposed_s0")
ax.plot(d0["t"] * 1e3, d0["ref"][:, jc, 0], color=TXT, lw=2, label="FD reference")
seeds = sorted(int(os.path.basename(f)[10:-9]) for f in glob.glob("results/proposed_s*_pred.npz"))
for s, ls in zip(seeds, ("-", "--", ":", "-.", (0, (5, 1)), (0, (1, 3)), (0, (3, 1, 1, 1)))):
    ds = P(f"proposed_s{s}"); ax.plot(ds["t"] * 1e3, ds["pred"][:, jc, 0], color=C2, ls=ls, lw=1.3, label=f"DD-PINN seed {s}")
dv = P("vanilla"); ax.plot(dv["t"] * 1e3, dv["pred"][:, jc, 0], color=C1, label="Single-network PINN (B1)")
ax.axhspan(G.T_BOND_MIN, G.T_BOND_MAX, color=C3, alpha=0.12, lw=0)
ax.text(0.03, 228, "bonding window 221–350 °C", fontsize=7, color=TXT2)
ax.set_xlabel("t (ms)"); ax.set_ylabel("Solder temperature at x = 0 (°C)"); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
fig.savefig("figs/fig4_history.png"); plt.close(fig)

# ---------- Fig 5: loss history ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
h = R("proposed_s0")["history"]; it = [r["it"] for r in h]
for key, col in (("pde", C1), ("top", C2), ("ib", C3), ("ia", C4)):
    axs[0].semilogy(it, [r[key] for r in h], color=col, label={"pde": "PDE", "top": "top flux", "ib": "solder/chip", "ia": "glass/solder"}[key])
axs[0].axvline(4000, color=TXT2, lw=0.8, ls="--"); axs[0].text(4050, axs[0].get_ylim()[1] * 0.3, "L-BFGS", fontsize=7, color=TXT2)
axs[0].set_title("(a) DD-PINN loss terms (seed 0)", fontsize=8); axs[0].set_xlabel("iteration"); axs[0].legend(fontsize=7)
for tag, col, lab in (("proposed_s0", C2, "DD-PINN"), ("vanilla", C1, "B1 single-network"), ("abl_noflux", C3, "DD-PINN w/o flux scaling")):
    hh = R(tag)["history"]; axs[1].semilogy([r["it"] for r in hh], [r["loss"] for r in hh], color=col, label=lab)
axs[1].set_title("(b) total loss (note: loss scales differ)", fontsize=8); axs[1].set_xlabel("iteration"); axs[1].legend(fontsize=7)
fig.savefig("figs/fig5_loss.png"); plt.close(fig)

# ---------- Fig 6: process window ----------
pw = np.load("results/process_window.npz")
Q, TON = np.meshgrid(pw["q"] / 1e7, pw["t_on"] * 1e3)
fig, ax = plt.subplots(figsize=(4.8, 3.4)); ax.grid(False)
ax.contourf(Q, TON, pw["peak"], levels=[221, 350], colors=[C3], alpha=0.25)
cs = ax.contour(Q, TON, pw["peak"], levels=[150, 221, 350, 450], colors=[TXT2], linewidths=0.8)
ax.clabel(cs, fmt="%d °C", fontsize=7)
ax.plot(8, 1.0, "o", ms=8, mfc=C2, mec="white", mew=2); ax.text(7.2, 0.9, "nominal", fontsize=7)
ax.text(10.5, 0.45, "cold joint", fontsize=8, color=TXT2); ax.text(11.5, 1.6, "over-temperature", fontsize=8, color=TXT2)
ax.text(5.6, 1.62, "bonding window", fontsize=8, color="#00785f", rotation=-40)
ax.set_xlabel("Peak laser flux q₀ (×10⁷ W/m²)"); ax.set_ylabel("Irradiation time t_on (ms)")
fig.savefig("figs/fig6_process_window.png"); plt.close(fig)

# ---------- Fig 7: sensitivity ----------
fa = json.load(open("results/fd_analysis.json"))
names = ["q_peak", "beam_w", "k_glass", "R_c", "k_solder", "k_GaN"]
labels = ["q₀", "w", "k_glass", "R_c", "k_solder", "k_GaN"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
st = [max(fa["sobol"][n]["ST"], 0) for n in names]; ci = [fa["sobol"][n]["ST_conf"] for n in names]
axs[0].barh(labels[::-1], st[::-1], xerr=ci[::-1], color=C1, height=0.55, error_kw=dict(ecolor=TXT2, lw=0.8))
axs[0].set_xlabel("Total-order Sobol index S_T"); axs[0].set_title(f"(a) global ({fa['sobol_runs']} FD runs)", fontsize=8)
loc = [fa["local_sensitivity"][n] for n in names]
axs[1].barh(labels[::-1], loc[::-1], color=[C2 if v > 0 else C1 for v in loc[::-1]], height=0.55)
axs[1].axvline(0, color=TXT2, lw=0.8); axs[1].set_xlabel("Normalised local sensitivity (∂y/∂p)(p/y)")
axs[1].set_title("(b) local (±5 %)", fontsize=8)
fig.savefig("figs/fig7_sensitivity.png"); plt.close(fig)

# ---------- Fig 8: R_c effect and beam profile ----------
rs = json.load(open("results/rc_sweep.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw=dict(wspace=0.4))
rc = [max(r["rc"], 3e-8) for r in rs]
axs[0].semilogx(rc, [r["gan_peak"] for r in rs], "o-", color=C2, ms=5, label="GaN chip peak")
axs[0].semilogx(rc, [r["solder_peak"] for r in rs], "s-", color=C1, ms=5, label="Solder peak")
axs[0].axhline(350, color=TXT2, ls="--", lw=0.8); axs[0].axhline(221, color=TXT2, ls=":", lw=0.8)
axs[0].text(3.5e-8, 355, "damage limit 350 °C", fontsize=7, color=TXT2); axs[0].text(3.5e-8, 226, "melting 221 °C", fontsize=7, color=TXT2)
axs[0].set_xlabel("R_c (m²·K/W); leftmost point = 0"); axs[0].set_ylabel("T at t = 1 ms (°C)")
axs[0].set_title("(a) contact resistance", fontsize=8); axs[0].legend(fontsize=7, loc="center left")
bp = fa["beam_profile"]
for k_, col, lab in (("gaussian", C2, "Gaussian"), ("flat_top", C1, "Flat-top (same power)")):
    axs[1].plot(bp[k_]["x_um"], bp[k_]["T_solder"], color=col, label=f"{lab}: spread {bp[k_]['spread']:.1f} K")
axs[1].axvspan(0, 15, color=C3, alpha=0.1, lw=0); axs[1].text(0.5, axs[1].get_ylim()[0] + 0.3, "bonding region", fontsize=7, color=TXT2)
axs[1].set_xlabel("x (µm)"); axs[1].set_ylabel("Mean solder T (°C)"); axs[1].set_title("(b) lateral uniformity", fontsize=8)
axs[1].legend(fontsize=7)
fig.savefig("figs/fig8_reliability.png"); plt.close(fig)

# ---------- Fig 9: inverse problem ----------
inv = sorted(glob.glob("results/inv_n*.json"))
if inv:
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    true = None
    for f, col in zip(inv, (C1, C2, C3)):
        r = json.load(open(f)); res = r["result"]; true = res["rc_true"]
        hh = r["history"]; k2, Hh = G.LAYERS[1][2], sum(l[1] for l in G.LAYERS)
        ax.semilogy([q["it"] for q in hh], [q["rc_star"] * Hh / k2 for q in hh], color=col,
                    label=f"noise {res['noise']*100:.0f} %: R_c = {res['rc_est']:.2e}")
    ax.axhline(true, color=TXT, ls="--", lw=1); ax.text(2600, true * 0.88, "true R_c = 1e-6", fontsize=7)
    ax.set_xlabel("iteration"); ax.set_ylabel("Estimated R_c (m²·K/W)"); ax.legend(fontsize=7)
    fig.savefig("figs/fig9_inverse.png"); plt.close(fig)
print(sorted(os.listdir("figs")))
