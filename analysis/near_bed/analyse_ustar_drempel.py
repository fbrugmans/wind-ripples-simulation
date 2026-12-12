"""Aanvulling op analyse_ustar_begin.py (11 dec. 2026, ACHTERAF, beschrijvend): eerste reliëf bij lagere grenzen.
Aanleiding (Brugmans): de eerste strepen in de veldproef waren zeer laag, vooral herkenbaar aan sortering; de grens rms >= 0.4 mm lager leggen is niet per se verkeerd.
Per u* en grens (rms 0.15/0.20/0.25/0.30/0.40 mm): eerste opname waarop de over de zaden gemiddelde rms de grens haalt: tijd, opgetelde inslagen per mm, piek van f P,
en aandeel variantie in 20-100 mm. Ook rms op 0/5/10/15/30 s (vlak bed met beginruis: 0.10 mm).
Gebruik:  python3 analyse_ustar_drempel.py <map met runs>
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("ub", os.path.join(HIER, "analyse_ustar_begin.py"))
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
sys.argv = [sys.argv[0], "/nonexistent"]  # analyse_ustar_begin drukt dan alleen 'geen runs' af
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    UB = importlib.util.module_from_spec(s); s.loader.exec_module(UB)
GRENZEN = [0.15, 0.20, 0.25, 0.30, 0.40]
print("Eerste reliëf bij lagere grenzen, _OAL, vlak bed, zaden", UB.ZADEN, "- achteraf, beschrijvend (LEESMIJ 11 dec.).\n")
for r, u in UB.REEKSEN:
    D = [np.load(os.path.join(MAP, f"c23_z{z}_{r}.npz")) for z in UB.ZADEN if os.path.exists(os.path.join(MAP, f"c23_z{z}_{r}.npz"))]
    dx, dz = float(D[0]["dx"]), float(D[0]["dz"]); t = D[0]["t"]; L = D[0]["h"].shape[1] * dx
    cum = np.mean([np.cumsum(d["ins"].sum(1)) / L for d in D], 0)
    n = np.searchsorted(t, 400) + 1
    pk, rms, a2 = [], [], []
    for i in range(min(n, len(t))):
        P, R = [], []
        for d in D:
            h = d["h"][i] * dz; f, p = UB.spec(h.astype(float), dx); P.append(p); R.append(h.std())
        P = np.mean(P, 0); lam = 1 / f; pk.append(UB.piek(f, P)); rms.append(np.mean(R)); a2.append(P[(lam >= 20) & (lam < 100)].sum() / P.sum())
    rms = np.array(rms)
    print(f"_{r}: u* {u:.2f}; rms op 0/5/10/15/30 s: " + " / ".join(f"{rms[np.argmin(np.abs(t - v))]:.2f}" for v in (0, 5, 10, 15, 30)))
    print(f"  {'grens':>5s} {'t (min)':>7s} {'inslagen/mm':>11s} {'piek mm':>7s} {'% 20-100':>8s}")
    for g in GRENZEN:
        k = np.where(rms >= g)[0]
        if len(k): i = k[0]; print(f"  {g:5.2f} {t[i] / 60:7.2f} {cum[i]:11.0f} {pk[i]:7.0f} {100 * a2[i]:8.1f}")
        else: print(f"  {g:5.2f}  niet binnen {t[n - 1] / 60:.1f} min")
    print()
