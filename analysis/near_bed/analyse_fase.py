"""Plaats of sterkte van de windversnelling (vastgelegd 18 nov. 2026, LEESMIJ; beschrijvend; punt (b) van Brugmans).

Artikelmodel (_SR0-instellingen), u* 0.35, zaden 271-274, 2 uur. Venster 90 < t <= 120 min; vergelijking gepaard per zaad met _SR0 in hetzelfde venster.
  fase (MOD_DFASE, sterkte gelijk):    _FD33M (-33 gr: maximum op de kam, 0 gr)  _FD15M (-15: 18 gr)  _FD12P (+12: 45 gr)  _FD24P (+24: 57 gr)
  sterkte (MOD_F, fase gelijk 33 gr):  _FF050 (x0.5)  _FF075 (x0.75)  _FF125 (x1.25)  _FF155 (x1.55)
  samen:                               _FC (+18 gr = 51 gr en x1.55: plaats en sterkte van de wind met stroperige laag en kromming bij 127 mm)
Maten: meetregel van het artikel (measure.py): ribbels per m, L, H, I, S, SI en RI uit de gemiddelden, SI, tan i, tan s per ribbel gemiddeld, migratie (mm/min).
Geen toets als er minder dan 2 ribbels per m bed per opname zijn.
Gebruik (vanuit de map met de runs):  python3 analyse_fase.py [map runs] [map SR0]
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))   # release 1.3: analysis/measure.py
import numpy as np
import measure as M, article_numbers as AN

MAP = sys.argv[1] if len(sys.argv) > 1 else "."; MREF = sys.argv[2] if len(sys.argv) > 2 else MAP
ZADEN = (271, 272, 273, 274); T0, T1 = 5400, 7200
REEKS = [("SR0", "theorie ruw bed: fase 33 gr, sterkte x1", MREF),
         ("FD33M", "fase 0 gr (maximum op de kam), sterkte x1", MAP), ("FD15M", "fase 18 gr, sterkte x1", MAP),
         ("FD12P", "fase 45 gr, sterkte x1", MAP), ("FD24P", "fase 57 gr, sterkte x1", MAP),
         ("FF050", "fase 33 gr, sterkte x0.5", MAP), ("FF075", "fase 33 gr, sterkte x0.75", MAP),
         ("FF125", "fase 33 gr, sterkte x1.25", MAP), ("FF155", "fase 33 gr, sterkte x1.55", MAP),
         ("FC", "fase 51 gr, sterkte x1.55 (als stroperige laag + kromming)", MAP)]
MATEN = ("n", "L", "H", "S", "SI", "SIr", "RI", "tani", "tans", "v")


def per_zaad(map_, reeks):
    B, nrec, Lb = M.measure(map_, reeks, T0, T1)
    if nrec == 0: return None
    v = AN.migration(map_, reeks, T0, T1); uit = {}
    for j, z in enumerate(ZADEN):
        q = B[B[:, 4] == z]; nz = nrec / 4
        if len(q) == 0: uit[z] = dict(n=0.0); continue
        L, H, I, S = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        uit[z] = dict(n=len(q) / nz / (Lb / 1000), L=L.mean(), H=H.mean(), S=S.mean(), SI=I.mean() / S.mean(), SIr=np.mean(I / S), RI=np.mean(L / H),
                      tani=np.mean(H / I), tans=np.mean(H / S), v=v[j] if j < len(v) else np.nan)
    return uit


def f(x, fm): return "   -" if x is None or not np.isfinite(x) else fm.format(x)


if __name__ == "__main__":
    print("Plaats of sterkte van de windversnelling; artikelmodel, u* 0.35, 90-120 min, zaden 271 / 272 / 273 / 274. Beschrijvend.")
    print("SI = uit de gemiddelden; SIr, RI, tan i, tan s = per ribbel berekend en gemiddeld (als 1983). Veld 1983: L 107, H 5, S 27, SI 2.96, SIr 3, RI 22, tan i 0.05, tan s 0.20.\n")
    R = {}
    fm = dict(n="{:4.1f}", L="{:5.0f}", H="{:4.1f}", S="{:4.0f}", SI="{:4.2f}", SIr="{:4.2f}", RI="{:4.1f}", tani="{:5.3f}", tans="{:5.3f}", v="{:5.1f}")
    print(f"{'reeks':6s} {'per m':>5s} {'L':>5s} {'H':>4s} {'S':>4s} {'SI':>4s} {'SIr':>4s} {'RI':>4s} {'tan i':>5s} {'tan s':>5s} {'v':>5s}   (gemiddelde over de zaden)")
    for naam, oms, m in REEKS:
        if not all(os.path.exists(os.path.join(m, f"c23_z{z}_{naam}.npz")) for z in ZADEN): print(f"{naam:6s} ontbreekt"); continue
        R[naam] = per_zaad(m, naam); P = R[naam]
        gem = {k: np.nanmean([P[z].get(k, np.nan) for z in ZADEN]) for k in MATEN}
        flag = "  GEEN TOETS (< 2 ribbels per m)" if any(P[z]["n"] < 2 for z in ZADEN) else ""
        print(f"{naam:6s} " + " ".join(f(gem[k], fm[k]) for k in MATEN) + f"   {oms}{flag}")
    print("\nGepaard met SR0, per zaad 271 / 272 / 273 / 274, en het aantal zaden met een verschil > 0:")
    for naam, oms, m in REEKS[1:]:
        if naam not in R or "SR0" not in R: continue
        print(f"  {naam} ({oms})")
        for k in ("SIr", "SI", "S", "L", "H", "tani", "tans", "v"):
            d = [R[naam][z].get(k, np.nan) - R["SR0"][z].get(k, np.nan) for z in ZADEN]
            print(f"     {k:5s} " + " / ".join(f(x, "{:+.3f}" if k in ('tani', 'tans') else "{:+.2f}") for x in d) + f"   ({sum(1 for x in d if np.isfinite(x) and x > 0)}/4 > 0)")
