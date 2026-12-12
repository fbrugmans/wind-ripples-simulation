"""12 dec. 2026 (vraag Brugmans; achteraf, beschrijvend): glijden over de kam in _ALV9 (= _OAL + plaatselijke opname 1e9), 60-120 min, 4 zaden.
Netto verandering per proces naar plaats t.o.v. de kam, stroom over de kam (kruipen, glijden, lawine), starts en stops van glijden. Uitvoer startscripts/glijkam.txt. Gebruik: python3 analyse_glijkam.py [map met runs]."""
import os, sys, numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
O = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUNS", ".")   # release 1.3.1: folder with the runs
src = open(os.path.join(HIER, "analyse_maatgrens.py")).read(); src = src[:src.index('print("Wat begrenst')]
MG = {"__file__": os.path.join(HIER, "analyse_maatgrens.py")}; sys.argv = [sys.argv[0], O]; exec(compile(src, "analyse_maatgrens.py", "exec"), MG)
M, RM = MG["M"], MG["RM"]
PROC = ["overig", "kruipen", "glijden", "lawine", "landen", "wegslaan", "wind"]
B = np.arange(-60, 62, 2.0)                       # randen in mm t.o.v. de kam
res = []
for z in (271, 272, 273, 274):
    f = os.path.join(O, f"c23_z{z}_ALV9.npz"); R = MG["run"](f); q = np.load(f)
    ae = q["ae"].astype(np.int64) * R["dz"]
    P = np.concatenate([R["P"][:, :5], (R["P"][:, 5] + ae)[:, None], (-ae)[:, None]], axis=1)
    H, dx, N = R["H"], R["dx"], R["N"]; tt = np.concatenate([[0.0], R["t"]]); x = np.arange(N) * dx
    S = np.zeros((len(PROC), len(B) - 1)); n = 0; Hs = []; Ls = []
    for i in range(len(tt) - 1):
        if tt[i] < 3600 or tt[i + 1] > 7200: continue
        hm = M.smooth(0.5 * (H[i] + H[i + 1])); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=3.0)
        dtm = (tt[i + 1] - tt[i]) / 60
        off = (np.arange(-150, 151)) ; offmm = off * dx
        for r in rip:
            if r["H"] < 2.5: continue
            k = (r["c"] + off) % N
            for p in range(len(PROC)):
                v = P[i][p, k] / dtm                 # mm/min per kolom
                S[p] += np.histogram(offmm, B, weights=v)[0] / np.histogram(offmm, B)[0]
            n += 1; Hs.append(r["H"]); Ls.append(r["L"])
    res.append((S / n, n, np.mean(Hs), np.mean(Ls)))
S = np.mean([r[0] for r in res], 0); mid = 0.5 * (B[1:] + B[:-1])
print("ribbels per zaad", [r[1] for r in res], "H", [round(r[2], 1) for r in res], "L", [round(r[3]) for r in res])
print("netto verandering per proces (mm/min) naar plaats t.o.v. de kam (mm; + = met de wind mee), 60-120 min, gemiddelde 4 zaden")
print(f"{'x':>5s} " + " ".join(f"{p:>9s}" for p in PROC))
for j, m in enumerate(mid):
    if abs(m) <= 31: print(f"{m:5.0f} " + " ".join(f"{S[p, j]:+9.3f}" for p in range(len(PROC))))
# stroom over de kam per proces: - som van de netto verandering van -60 mm tot de kam (mm^2/min = mm3 per mm breedte per min)
up = mid < 0
for p in (1, 2, 3):
    Fz = [-(r[0][p, up] * 2.0).sum() for r in res]
    print(f"stroom over de kam door {PROC[p]}: {np.mean(Fz):+.3f} mm2/min (zaden " + " / ".join(f"{v:+.3f}" for v in Fz) + ")")
    dn = (mid > 0) & (mid <= 10); print(f"   neergelegd 0..+10 mm achter de kam: {(S[p, dn] * 2).sum():+.3f} mm2/min; +10..+30: {(S[p, (mid > 10) & (mid <= 30)] * 2).sum():+.3f}")
# starts en stops van glijden (pak/leg, ctx glijden = index 4/5) naar plaats t.o.v. de kam, korrels per mm per min per ribbel
St = np.zeros(len(B) - 1); Sp = np.zeros(len(B) - 1); n = 0
for z in (271, 272, 273, 274):
    f = os.path.join(O, f"c23_z{z}_ALV9.npz"); R = MG["run"](f); q = np.load(f); G = q["gp"].astype(np.int64)
    H, dx, N = R["H"], R["dx"], R["N"]; tt = np.concatenate([[0.0], R["t"]]); x = np.arange(N) * dx; off = np.arange(-150, 151); offmm = off * dx
    for i in range(len(tt) - 1):
        if tt[i] < 3600 or tt[i + 1] > 7200: continue
        hm = M.smooth(0.5 * (H[i] + H[i + 1])); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=3.0); dtm = (tt[i + 1] - tt[i]) / 60
        for r in rip:
            if r["H"] < 2.5: continue
            k = (r["c"] + off) % N
            St += np.histogram(offmm, B, weights=G[i, 4, k] / dtm)[0] / 2.0; Sp += np.histogram(offmm, B, weights=G[i, 5, k] / dtm)[0] / 2.0; n += 1
St /= n; Sp /= n
print("glijden: starts en stops per mm per min per ribbel naar plaats t.o.v. de kam")
for j, m in enumerate(mid):
    if abs(m) <= 41: print(f"{m:5.0f}  start {St[j]:7.2f}  stop {Sp[j]:7.2f}")
print("aandeel starts in -10..0 mm:", round(St[(mid > -10) & (mid < 0)].sum() / St.sum(), 2), " in -40..0:", round(St[(mid > -40) & (mid < 0)].sum() / St.sum(), 2), " achter de kam (>0):", round(St[mid > 0].sum() / St.sum(), 2))
print("aandeel stops 0..+10 mm:", round(Sp[(mid > 0) & (mid < 10)].sum() / Sp.sum(), 2), " 0..+30:", round(Sp[(mid > 0) & (mid < 30)].sum() / Sp.sum(), 2))
