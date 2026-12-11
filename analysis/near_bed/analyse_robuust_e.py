"""Robuustheid van het artikelmodel (vastgelegd 20 nov. 2026, LEESMIJ; beschrijvend; punt (e) van Brugmans).

Reeksen (startscripts/robuust_e.sh), 2 uur, venster 90 < t <= 120 min, 4 zaden, gepaard met _SR0 in hetzelfde venster:
  _ROTF0 noodrem op de wind uit (TF_BEGRENS=0)          _ROWZ1 / _ROWZ3 tempo voortglijden 1e8 / 3e9 (artikel 1e9)
  _ROKB2 / _ROKB8 trede van de kruipblokkade 0.2 / 0.8 mm (artikel 0.4)   _ROPL / _ROPH kruipsterkte p_cr 0.1587 / 0.2645 (artikel 0.2116, -+25 %)
  _ROLX domein 4280 mm (artikel 2140)                   _ROC44 cel 0.4 x 0.4 mm (artikel 0.4 x 0.2; beginruis één cel)
Maten: meetregel van het artikel (analyse_fase.per_zaad: ribbels per m, L, H, S, SI, SI per ribbel, RI, tan i, tan s, migratie) en de vormmaat Sk uit de gekoppelde
harmonischen (analyse_bandfase, f0 = piek van f P per reeks, breedte 0.46 f0); noodrem: deel van de profielbijwerkingen waar de begrenzing ingrijpt (of zou ingrijpen).
Gebruik:  python3 analyse_robuust_e.py <map runs> <map SR0>
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np, importlib.util
def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
MAP = sys.argv[1] if len(sys.argv) > 1 else "."; MREF = sys.argv[2] if len(sys.argv) > 2 else MAP
sys.argv = sys.argv[:1]
AF, BF, PS = laad("analyse_fase"), laad("analyse_bandfase"), laad("analyse_powerspectrum")
ZADEN = (271, 272, 273, 274); T0, T1 = 5400, 7200
REEKS = [("SR0", "artikelmodel", MREF), ("ROTF0", "noodrem uit", MAP), ("ROWZ1", "glijtempo 1e8", MAP), ("ROWZ3", "glijtempo 3e9", MAP),
         ("ROKB2", "trede 0.2 mm", MAP), ("ROKB8", "trede 0.8 mm", MAP), ("ROPL", "p_cr -25 %", MAP), ("ROPH", "p_cr +25 %", MAP),
         ("ROLX", "domein 4280 mm", MAP), ("ROC44", "cel 0.4 x 0.4 mm", MAP)]


def sk_per_zaad(m, naam):
    f, p, n = PS.psd(m, naam, T0, T1); g = PS.glad_log(f, p); f0 = f[np.argmax(f * g)]; BF.F0 = f0; BF.S = 0.46 * f0; uit = {}
    for z in ZADEN:
        d = np.load(os.path.join(m, f"c23_z{z}_{naam}.npz")); dx, dz = float(d["dx"]), float(d["dz"]); s = BF.Som()
        for i in np.where((d["t"] > T0 + 1e-9) & (d["t"] <= T1 + 1e-9))[0]: s.voeg(d["h"][i] * dz, dx)
        o = s.uit(); uit[z] = BF.vormmaten(o["pb"], o["hb"])["Sk"]
    return uit, 1 / f0


def noodrem(m, naam):
    v = []
    for z in ZADEN:
        d = np.load(os.path.join(m, f"c23_z{z}_{naam}.npz"))
        if "beperk" not in d.files: return np.nan
        k = (d["t"] > T0 + 1e-9) & (d["t"] <= T1 + 1e-9); b = np.asarray(d["beperk"])[k]; v.append(b[:, 1].sum() / max(b[:, 0].sum(), 1))
    return float(np.mean(v))


if __name__ == "__main__":
    print("Robuustheid van het artikelmodel; 90-120 min, 4 zaden 271 / 272 / 273 / 274, gepaard met _SR0. Beschrijvend.")
    print("SI uit gemiddelden; SIr, RI, tan i, tan s per ribbel; Sk = scheefheid van de vorm uit de gekoppelde harmonischen (> 0 steile lij met de wind mee);")
    print("noodrem = deel van de profielbijwerkingen waar de luchtschuifspanning boven rho u*^2 komt (bij 'noodrem uit' alleen geteld). Veld 1983: L 107, H 5, SI 2.96, SIr 3.\n")
    R, SK = {}, {}
    print(f"{'reeks':6s} {'':18s} {'per m':>5s} {'L':>5s} {'H':>4s} {'S':>4s} {'SI':>5s} {'SIr':>5s} {'RI':>5s} {'tan i':>6s} {'tan s':>6s} {'v':>5s} {'f0':>5s} {'Sk':>6s} {'noodrem':>8s}")
    for naam, oms, m in REEKS:
        if not all(os.path.exists(os.path.join(m, f"c23_z{z}_{naam}.npz")) for z in ZADEN): print(f"{naam:6s} {oms:18s} ontbreekt"); continue
        R[naam] = AF.per_zaad(m, naam); SK[naam], f0 = sk_per_zaad(m, naam); P = R[naam]
        g = {k: np.nanmean([P[z].get(k, np.nan) for z in ZADEN]) for k in AF.MATEN}
        flag = "  GEEN TOETS (< 2 ribbels per m)" if any(P[z]["n"] < 2 for z in ZADEN) else ""
        print(f"{naam:6s} {oms:18s} {g['n']:5.1f} {g['L']:5.0f} {g['H']:4.1f} {g['S']:4.0f} {g['SI']:5.2f} {g['SIr']:5.2f} {g['RI']:5.1f} {g['tani']:6.3f} {g['tans']:6.3f} {g['v']:5.1f}"
              f" {f0:5.0f} {np.mean(list(SK[naam].values())):+6.2f} {noodrem(m, naam):8.3f}{flag}")
    print("\nGepaard met SR0 per zaad 271 / 272 / 273 / 274 (aantal zaden > 0):")
    for naam, oms, m in REEKS[1:]:
        if naam not in R: continue
        print(f"  {naam} ({oms})")
        for k in ("SIr", "SI", "L", "H", "S", "tani", "tans", "v"):
            d = [R[naam][z].get(k, np.nan) - R["SR0"][z].get(k, np.nan) for z in ZADEN]
            print(f"     {k:5s} " + " / ".join(AF.f(x, "{:+.3f}" if k in ('tani', 'tans') else "{:+.2f}") for x in d) + f"   ({sum(1 for x in d if np.isfinite(x) and x > 0)}/4 > 0)")
        d = [SK[naam][z] - SK["SR0"][z] for z in ZADEN]
        print(f"     Sk    " + " / ".join(f"{x:+.2f}" for x in d) + f"   ({sum(x > 0 for x in d)}/4 > 0)")
