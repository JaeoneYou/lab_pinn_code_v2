"""Wavelength–material matching analysis (FD reference).

The laser wavelength decides in which layer the beam is absorbed:
  UV-front   : photon energy above the GaN band gap -> absorbed at the chip top        (src="top")
  NIR-front  : GaN is transparent -> absorbed by the metal/solder under the chip       (src="ib")
  NIR-back   : glass is transparent -> absorbed by the metal/solder above the glass    (src="ia")
Absorbed fraction A = (1 - R_entry) * A_abs, where R_entry is the Fresnel loss at the
entry surface and A_abs the absorptance of the absorbing layer.

Because conduction with constant properties is linear, every temperature rise scales
with the absorbed flux. One FD run per case gives the rise per unit absorbed flux;
the incident-flux window for any absorptance follows by division.
"""
import json
import numpy as np
import generate_lab_data as G

Q_REF = 8e7                     # absorbed peak flux of the reference runs [W/m2]
T_MIN, T_MAX = G.T_BOND_MIN, G.T_BOND_MAX
fres = lambda n: ((n - 1) / (n + 1)) ** 2
CASES = {
    # name: (src, entry index n, absorptance of the absorbing layer: nominal, range)
    "UV-front (355 nm)":  ("top", 2.78, (1.0, 1.0)),   # GaN absorbs above the gap; n at 3.4 eV
    "NIR-front (1064 nm)": ("ib", 2.30, (0.1, 0.7)),   # through GaN; metal/solder absorptance swept
    "NIR-back (1064 nm)":  ("ia", 1.50, (0.1, 0.7)),   # through glass; metal/solder absorptance swept
}

def metrics(r):
    T = r["T"]; m = r["mat"]; x = r["x"]
    n_on = int(np.argmin(abs(r["t"] - G.T_ON)))
    bond = x <= 15e-6
    sol = T[n_on][m == 1][:, bond]
    return dict(solder_peak=float(sol.max()), solder_min_bond=float(sol.min()),
                gan_peak=float(T[n_on][m == 2].max()), glass_peak=float(T[n_on][m == 0].max()),
                glass_top_mean=float(T[n_on][m == 0][-1].mean()))

out = {"q_ref_absorbed": Q_REF, "cases": {}}
for name, (src, n_entry, (a_lo, a_hi)) in CASES.items():
    r = G.solve_fd(Q_REF, 1e-6, verbose=False, src=src)
    M = metrics(r)
    rise = {k: v - G.T0 for k, v in M.items()}
    per_q = rise["solder_peak"] / Q_REF          # K per (W/m2) absorbed
    qa_min, qa_max = (T_MIN - G.T0) / per_q, (T_MAX - G.T0) / per_q   # absorbed window
    # chip and glass at the window centre (absorbed flux at the solder-peak midpoint)
    qa_mid = 0.5 * (qa_min + qa_max)
    gan_mid = G.T0 + rise["gan_peak"] * qa_mid / Q_REF
    glass_mid = G.T0 + rise["glass_peak"] * qa_mid / Q_REF
    A_entry = 1 - fres(n_entry)
    A_grid = np.linspace(a_lo, a_hi, 13)
    out["cases"][name] = dict(
        src=src, entry_index=n_entry, entry_transmission=A_entry, absorptance_range=[a_lo, a_hi],
        reference_metrics=M, gan_over_solder_rise=rise["gan_peak"] / rise["solder_peak"],
        absorbed_window=[qa_min, qa_max], window_width_rel=(qa_max - qa_min) / qa_mid,
        gan_at_window_centre=gan_mid, glass_at_window_centre=glass_mid,
        incident_window=dict(A_abs=A_grid.tolist(),
                             q_min=(qa_min / (A_entry * A_grid)).tolist(),
                             q_max=(qa_max / (A_entry * A_grid)).tolist()),
    )
    # contact-resistance sensitivity per case (absorbed flux fixed at the window centre)
    rc_rows = []
    for rc in (0.0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5):
        rr = G.solve_fd(qa_mid, rc, verbose=False, src=src)
        rc_rows.append(dict(rc=rc, **metrics(rr)))
    out["cases"][name]["rc_sweep"] = rc_rows

json.dump(out, open("results/wavelength_analysis.json", "w"), indent=1)
for name, c in out["cases"].items():
    print(f"{name:22s} GaN/solder rise {c['gan_over_solder_rise']:.3f} | absorbed window "
          f"{c['absorbed_window'][0]/1e7:.2f}-{c['absorbed_window'][1]/1e7:.2f}e7 | chip at centre {c['gan_at_window_centre']:.0f} C"
          f" | glass {c['glass_at_window_centre']:.0f} C | entry T {c['entry_transmission']:.3f}")
    for row in c["rc_sweep"]:
        print(f"    Rc {row['rc']:.0e}: solder {row['solder_peak']:.1f}  GaN {row['gan_peak']:.1f}  glass {row['glass_peak']:.1f}")
