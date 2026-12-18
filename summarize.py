"""results/*.json 을 표(Table 3, 4, 5)용 수치로 요약 — 시드 묶음은 평균 ± 표준편차"""
import json, glob, re
import numpy as np
rows = {}
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f))
    if "result" not in d: continue
    r = d["result"]; rows[r["tag"]] = r

groups = {}
for t, r in rows.items():
    g = re.sub(r"_s\d+$", "", t); groups.setdefault(g, []).append(r)

def ms(v):
    v = np.array(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
def msK(v):
    v = np.array(v, float)
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"

print(f"{'group':18s} {'n':>2s} {'relL2':>16s} {'maxErr(K)':>14s} {'peak(°C)':>14s} {'train(s)':>8s}")
for g, rs in groups.items():
    print(f"{g:18s} {len(rs):2d} {ms([r['rel_l2'] for r in rs]):>16s} {msK([r['max_abs_err_K'] for r in rs]):>14s} "
          f"{msK([r['peak_solder_pinn'] for r in rs]):>14s} {np.mean([r['train_time_s'] for r in rs]):8.0f}")
print()
for t, r in rows.items():
    if r.get("inverse") or r.get("inverse_abs"):
        print(f"{t:12s} noise {r['noise']:.2f}  R_c est {r['rc_est']:.3e} (true {r['rc_true']:.1e})  "
              f"A scale est {r.get('A_scale_est', 1):.3f} (true 1)  relL2 {r['rel_l2']:.3f}")
ref = next(iter(rows.values()))
print(f"\nFD solder peak (UV case) {ref['peak_solder_ref']:.1f} °C")
for g in ("nirfront", "nirback"):
    if g in groups: print(f"FD solder peak ({g}) {groups[g][0]['peak_solder_ref']:.1f} °C")
