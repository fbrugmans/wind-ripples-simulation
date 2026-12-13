# toets: geeft samenvoegen tot 30 s (zoals kamverlies) een kleinere kam/dal-verhouding van de inslagen dan 5 s (kambaan)? zelfde ribbelregels.
import sys, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # release 1.3.2: analysis/
sys.path.insert(0, R); sys.path.insert(0, os.path.join(os.path.dirname(R), "model"))
import measure as M, ripple_measure as RM
D = sys.argv[1] if len(sys.argv) > 1 else "."; ZONE = 5   # release 1.3.2: folder with the _IB runs
for z in (271, 272, 273, 274):
    q = np.load(f"{D}/c23_z{z}_IB.npz"); dz = float(q["dz"]); ins = q["ib"][:, :, 0, :].sum(1).astype(float); H = q["ibh"].astype(float) * dz; N = H.shape[1]; x = np.arange(N) * 0.4
    uit = {}
    for blok in (1, 6):
        k = d = 0.0
        for i0 in range(1, H.shape[0] - blok + 1, blok):
            a, b = H[i0 - 1], H[i0 + blok - 1]; tel = ins[i0:i0 + blok].sum(0)
            hm = M.smooth(0.5 * (a + b)); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=3.0)
            for r in rip:
                if r["H"] < 2.5: continue
                k += tel[(r["c"] + np.arange(-ZONE, ZONE + 1)) % N].sum(); d += tel[(r["t"] + np.arange(-ZONE, ZONE + 1)) % N].sum()
        uit[blok] = k / d
    print(z, f"kam/dal inslagen: opname 5 s {uit[1]:.2f}, samengevoegd 30 s {uit[6]:.2f}")
