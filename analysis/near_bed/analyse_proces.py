"""INVLOED VAN DE WINDVERSNELLING PER PROCES OP DE SCHEEFHEID (vastgelegd 30 nov. 2026, LEESMIJ; toets B1 vooraf vastgelegd).
Basis _OLPJ = _OAL zonder plafond (alleen Jackson-Hunt, J). Per proces J uit:
  _OPS  J niet op de sprongen (lucht; MOD_ZC=-1000),  _OPG  J niet op voortglijden (MOD_FG=0),  _OPK  J niet op de kruipafstand (KRUIP_WIND=0);
  _OLP0 J nergens (windoal.sh; zaad 272 gestopt op 95 min, dus 3 zaden).
Bijdrage van een proces = _OLPJ - variant, gepaard per zaad (Sk, SI, L, H, tan i, tan s, v). Totaal = _OLPJ - _OLP0; som van de drie bijdragen
tegen het totaal = maat voor samenwerking (beschrijvend).
B1: een proces 'draagt bij' aan de scheefheid als Sk(_OLPJ) - Sk(variant) > 0 in >= 3/4 zaden EN gemiddeld >= 0.2 (padruis MOD_ZC ~0.1, windoak.txt).
Gebruik:  python3 analyse_proces.py [map]
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
sys.argv = sys.argv[:1]


def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


RE = laad("analyse_robuust_e"); AF = RE.AF; ALLE = (271, 272, 273, 274)
REEKS = [("OLPJ", "J overal (basis)"), ("OPS", "J niet op sprongen"), ("OPG", "J niet op voortglijden"),
         ("OPK", "J niet op kruipafstand"), ("OLP0", "J nergens")]
VARIANT = {"OPS": "sprongen", "OPG": "voortglijden", "OPK": "kruipafstand"}
VENSTERS = ((5400, 7200, "90-120 min"), (12600, 14400, "210-240 min"))
MATEN = ("Sk", "SI", "SIr", "L", "H", "tani", "tans", "v")


def zaden(naam, t1):
    z_ = []
    for z in ALLE:
        f = os.path.join(MAP, f"c23_z{z}_{naam}.npz")
        if os.path.exists(f) and float(np.load(f)["t"][-1]) >= t1 - 1e-9: z_.append(z)
    return z_


def meet(naam, t0, t1):
    zs = zaden(naam, t1)
    if not zs: return {}
    RE.T0, RE.T1, AF.T0, AF.T1 = t0, t1, t0, t1
    AF.ZADEN = zs; RE.ZADEN = zs
    P = AF.per_zaad(MAP, naam); sk, _ = RE.sk_per_zaad(MAP, naam)
    return {z: dict({k: P[z].get(k, np.nan) for k in MATEN if k != "Sk"}, Sk=sk[z], n=P[z]["n"]) for z in zs}


def f(x, fm="{:+.2f}"):
    return "  -  " if not np.isfinite(x) else fm.format(x)


if __name__ == "__main__":
    print(__doc__.split("Gebruik")[0])
    for t0, t1, lab in VENSTERS:
        print(f"Venster {lab}")
        R = {n: meet(n, t0, t1) for n, _ in REEKS}
        print(f"  {'reeks':5s} {'':26s} {'zaden':>6s} " + " ".join(f"{k:>6s}" for k in ("n/m",) + MATEN))
        for n, oms in REEKS:
            if not R[n]: print(f"  {n:5s} {oms:26s} ontbreekt / te kort"); continue
            g = {k: np.nanmean([R[n][z][k] for z in R[n]]) for k in ("n",) + MATEN}
            print(f"  {n:5s} {oms:26s} {len(R[n]):6d} " + " ".join(f"{g[k]:6.3f}" if k in ("tani", "tans") else f"{g[k]:6.2f}" for k in ("n",) + MATEN))
        B = R["OLPJ"]
        if not B: print(); continue
        print("  Bijdrage per proces = OLPJ - variant, per zaad 271/272/273/274 (aantal > 0):")
        som = {k: {} for k in MATEN}
        for v in ("OPS", "OPG", "OPK", "OLP0"):
            if not R[v]: continue
            for k in MATEN:
                d = {z: B[z][k] - R[v][z][k] for z in ALLE if z in B and z in R[v]}
                if v != "OLP0":
                    for z, x in d.items(): som[k][z] = som[k].get(z, 0.0) + x
                ok = [x for x in d.values() if np.isfinite(x)]
                print(f"    {v:4s} {k:5s} " + " / ".join(f(d.get(z, np.nan), "{:+.3f}" if k in ("tani", "tans") else "{:+.2f}") for z in ALLE)
                      + f"   gem {f(np.mean(ok) if ok else np.nan, '{:+.3f}')}  ({sum(x > 0 for x in ok)}/{len(ok)} > 0)")
            if v != "OLP0":
                d = [B[z]["Sk"] - R[v][z]["Sk"] for z in ALLE if z in B and z in R[v]]
                b1 = len(d) and sum(x > 0 for x in d) >= 3 and np.mean(d) >= 0.2
                print(f"    B1 {VARIANT[v]}: {'DRAAGT BIJ' if b1 else 'NIET (formeel)'} (Sk gem {np.mean(d):+.2f}, {sum(x > 0 for x in d)}/{len(d)} > 0)")
            print()
        if R["OLP0"]:
            print("  Som van de drie bijdragen tegen het totaal (OLPJ - OLP0), per zaad met OLP0:")
            for k in ("Sk", "SI"):
                zs = [z for z in R["OLP0"] if z in B and z in som[k]]
                print(f"    {k:3s} som " + " / ".join(f"z{z} {som[k][z]:+.2f}" for z in zs) + "   totaal " + " / ".join(f"z{z} {B[z][k] - R['OLP0'][z][k]:+.2f}" for z in zs))
        print()
