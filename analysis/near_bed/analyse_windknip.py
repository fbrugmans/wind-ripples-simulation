"""IS DE WINDKNIP NODIG? (vastgelegd 30 nov. 2026, LEESMIJ; toets W1 vooraf vastgelegd; weg 2, Brugmans).
Windknip = regel die voortglijden afknipt waar het bed achter de kam onder een lijn van 12 gr ligt (verslag eerder 'inslagschaduw').
_OAL (windknip aan, hoofdmap) tegen _OWK0 (WINDKNIP=0, ontwikkel/windknip), 4 zaden 271-274, gepaard per zaad; vensters 90-120 en 210-240 min.
W1 (210-240 min): de windknip draagt bij aan de scheefheid als Sk(_OAL) - Sk(_OWK0) > 0 in >= 3/4 zaden EN gemiddeld >= 0.2.
   Niet gehaald en gemiddeld verschil in Sk > -0.2: de regel is voor de scheefheid niet nodig (scheermes van Ockham: kandidaat om te schrappen).
   Zonder windknip juist schever (Sk lager met de regel, <= -0.2 in >= 3/4): beschrijvend, oordeel Brugmans. SI wordt naast Sk gemeld.
Gebruik:  python3 analyse_windknip.py
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]
def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RE = laad("analyse_robuust_e"); AF = RE.AF; ZADEN = (271, 272, 273, 274)
RUNS = os.environ.get("RUNS", ".")   # release 1.3: all runs in one folder
REEKS = [("OAL", "windknip aan (opgeruimd model)", RUNS), ("OWK0", "windknip uit", RUNS)]
VENSTERS = ((5400, 7200, "90-120 min"), (12600, 14400, "210-240 min"))
MATEN = ("Sk", "SI", "SIr", "L", "H", "tani", "tans", "v")
def meet(naam, m, t0, t1):
    RE.T0, RE.T1, AF.T0, AF.T1 = t0, t1, t0, t1; AF.ZADEN = ZADEN; RE.ZADEN = ZADEN
    P = AF.per_zaad(m, naam); sk, _ = RE.sk_per_zaad(m, naam)
    R = {z: dict({k: P[z].get(k, np.nan) for k in MATEN if k != "Sk"}, Sk=sk[z], n=P[z]["n"]) for z in ZADEN}
    for z in ZADEN:   # voortglijden: verplaatst volume in het venster (zelfde boekhouding als analyse_windoal.bedmaten), mm2/min
        d = np.load(os.path.join(m, f"c23_z{z}_{naam}.npz")); k = (d["t"] > t0 + 1e-9) & (d["t"] <= t1 + 1e-9)
        R[z]["glij"] = 60 * float(d["dx"]) * float(d["dz"]) * d["wr"][k, 1].sum() * 1e3 / (d["h"].shape[1] * float(d["dx"]) * (t1 - t0))
    return R
if __name__ == "__main__":
    print(__doc__.split("Gebruik")[0])
    for t0, t1, lab in VENSTERS:
        print(f"Venster {lab}"); R = {n: meet(n, m, t0, t1) for n, _, m in REEKS}
        for n, oms, _ in REEKS:
            g = {k: np.nanmean([R[n][z][k] for z in ZADEN]) for k in ("n",) + MATEN + ("glij",)}
            print(f"  {n:5s} {oms:32s} " + "  ".join(f"{k} {g[k]:.3f}" if k in ("tani", "tans") else f"{k} {g[k]:.2f}" for k in ("n",) + MATEN + ("glij",)))
        print("  Verschil OAL - OWK0 per zaad 271/272/273/274 (aantal > 0):")
        for k in MATEN + ("glij",):
            d = [R["OAL"][z][k] - R["OWK0"][z][k] for z in ZADEN]
            print(f"    {k:5s} " + " / ".join(f"{x:+.3f}" if k in ("tani", "tans") else f"{x:+.2f}" for x in d) + f"   gem {np.nanmean(d):+.3f}  ({sum(x > 0 for x in d)}/4 > 0)")
        if lab.startswith("210"):
            d = [R["OAL"][z]["Sk"] - R["OWK0"][z]["Sk"] for z in ZADEN]; gm = np.mean(d)
            if sum(x > 0 for x in d) >= 3 and gm >= 0.2: u = "GEHAALD: de windknip draagt bij aan de scheefheid"
            elif sum(x < 0 for x in d) >= 3 and gm <= -0.2: u = "NIET; zonder windknip juist schever (beschrijvend, oordeel Brugmans)"
            else: u = "NIET: de windknip is voor de scheefheid niet nodig (kandidaat om te schrappen)"
            print(f"  W1 {u} (Sk gem {gm:+.2f}, {sum(x > 0 for x in d)}/4 > 0)")
        print()
