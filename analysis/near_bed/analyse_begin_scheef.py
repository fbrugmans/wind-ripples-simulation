"""SCHEEFHEID IN DE EERSTE 30 MINUTEN VAN HET OPGERUIMDE MODEL _OAL (vastgelegd 29 nov. 2026, LEESMIJ; beschrijvend).
(a) golflengte uit het spectrum (piek van f x glad spectrum, 20-600 mm), rms; (b) SI en Sk uit de fasen van de harmonischen (analyse_bandfase.py),
met nulpunt uit ruis met hetzelfde spectrum; (c) meetregel van het verslag (analyse_fase.per_zaad). Zaden 271-274.
Gebruik:  python3 analyse_begin_scheef.py [map runs] [reeks]
"""
import os, sys, importlib.util
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np
MAP = sys.argv[1] if len(sys.argv) > 1 else "."; REEKS = sys.argv[2] if len(sys.argv) > 2 else "OAL"
sys.argv = sys.argv[:1]
def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
BF, PS, AF = laad("analyse_bandfase"), laad("analyse_powerspectrum"), laad("analyse_fase")
ZADEN = (271, 272, 273, 274)
VENSTERS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 15), (15, 20), (20, 30), (90, 120)]
rng = np.random.default_rng(29)
print(f"Scheefheid in de eerste 30 minuten, reeks _{REEKS}, zaden {ZADEN}; opname 30 s. Beschrijvend (LEESMIJ 29 nov.).")
print("f0: golflengte uit het spectrum (mm); rms bed (mm); fase-bin: SI en Sk van het ruwe bed gemiddeld per fase van de grondband; [nulpunt Sk min..max uit ruis];")
print("meetregel: ribbels per m, L, H, SI uit gemiddelden, SI per ribbel (alleen bij >= 2 ribbels per m). H/dz = hoogte in cellen (meetregel, anders 2 x rms).\n")
for a, b in VENSTERS:
    t0, t1 = a * 60.0, b * 60.0
    f, p, n = PS.psd(MAP, REEKS, t0, t1); g = PS.glad_log(f, p); k = (f >= 1 / 600) & (f <= 1 / 20)
    f0 = f[k][np.argmax((f * g)[k])]; BF.F0 = f0; BF.S = 0.46 * f0
    AF.T0, AF.T1 = t0, t1
    try: P = AF.per_zaad(MAP, REEKS)
    except Exception as e: P = None
    print(f"venster {a}-{b} min: golflengte (alle zaden samen) {1 / f0:.0f} mm")
    for z in ZADEN:
        d = np.load(os.path.join(MAP, f"c23_z{z}_{REEKS}.npz")); dx, dz = float(d["dx"]), float(d["dz"])
        idx = np.where((d["t"] > t0 + 1e-9) & (d["t"] <= t1 + 1e-9))[0]
        s = BF.Som(); nul = [BF.Som() for _ in range(5)]; rms = []
        for i in idx:
            h = d["h"][i] * dz; s.voeg(h, dx); rms.append(h.std())
            for q in nul:
                for _ in range(4): q.voeg(BF.surrogaat(h, rng), dx)
        mb = BF.vormmaten(s.uit()["pb"], s.uit()["hb"]); Skn = [BF.vormmaten(q.uit()["pb"], q.uit()["hb"])["Sk"] for q in nul]
        SIn = [BF.vormmaten(q.uit()["pb"], q.uit()["hb"])["SI"] for q in nul]
        buiten = "buiten" if (mb["Sk"] > max(Skn) or mb["Sk"] < min(Skn)) else "binnen"
        r = np.mean(rms); txt = f"  z{z}  n {len(idx):3d}  rms {r:5.2f}  fase-bin H {mb['H']:4.2f} SI {mb['SI']:4.2f} [{min(SIn):.2f}..{max(SIn):.2f}]  Sk {mb['Sk']:+5.2f} [{min(Skn):+.2f}..{max(Skn):+.2f}] {buiten}"
        q = P.get(z) if P else None
        if q and q.get("n", 0) >= 2: txt += f"  | meetregel {q['n']:4.1f}/m L {q['L']:4.0f} H {q['H']:4.1f} ({q['H'] / dz:.0f} cellen) SI {q['SI']:4.2f} SIr {q['SIr']:4.2f}"
        else: txt += f"  | meetregel {(q or {}).get('n', 0):4.1f}/m: geen maat ({2 * r / dz:.0f} cellen = 2 x rms)"
        print(txt, flush=True)
    print()
