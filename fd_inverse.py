"""Joint identification of absorptance scale A and contact resistance R_c with the FD model
(baseline for the PINN inverse problem). Temperature rise is linear in A, so for each R_c on a
log grid the best A follows by least squares; R_c is then picked by the smallest residual."""
import json
import numpy as np
import generate_lab_data as G

def sensor_rise(ref, sens):
    x, y = ref["x"], ref["y"]
    ix = [int(np.argmin(abs(x - xs))) for xs in sens["xs"]]
    jy = [int(np.argmin(abs(y - ys))) for ys in sens["ys"]]
    tm = ref["t"] <= G.T_ON + 1e-12
    return ref["T"][tm][:, jy, ix] - G.T0, tm

out = {}
RC_GRID = np.logspace(-8, -4.5, 36)
for src in ("ib", "top"):
    truth = G.solve_fd(8e7, 1e-6, verbose=False, src=src)
    units = {rc: G.solve_fd(8e7, rc, verbose=False, src=src) for rc in RC_GRID}
    rows = []
    for nz in (0.0, 0.01, 0.03):
        sens = G.make_sensors(truth, noise_levels=(nz,), seed=0)[nz]
        best = None
        for rc, u in units.items():
            U, tm = sensor_rise(u, sens)
            D = sens["T"][tm] - G.T0
            A = float((U * D).sum() / (U * U).sum())
            res = float(np.sqrt(((A * U - D) ** 2).mean()))
            if best is None or res < best[2]: best = (rc, A, res)
        rows.append(dict(noise=nz, rc_est=best[0], A_est=best[1], rms_K=best[2]))
    out[src] = rows
    for r in rows:
        print(f"{src:4s} noise {r['noise']:.2f}: R_c {r['rc_est']:.2e} (true 1e-6)  A {r['A_est']:.3f} (true 1)  rms {r['rms_K']:.2f} K")
json.dump(out, open("results/fd_inverse.json", "w"), indent=1)
