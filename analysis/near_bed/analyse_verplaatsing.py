"""PROCESANALYSE DEEL 1: AANLEIDING x VERPLAATSING MET SALTATIE (vastgelegd 2 dec. 2026, LEESMIJ; toets V1, rest beschrijvend).
Runs in ontwikkel/verplaatsing (patch_verplaatsing.py), op het minimale model _OAL, zaden 271-274, 4 uur, vanaf vlak bed met ruis:
  _VKG   kruipen met de glijregel (KRUIP_GLIJ=1: inslag duwt 2 kolommen = 0.8 mm, daarna door zolang de stuwdruk boven de glijdrempel, stopt in de windknip)
  _VGK   voortglijden met de kruipregel (GLIJ_KRUIP=1: wind zet in beweging zoals nu, daarna toevallige afstand l = 21 mm x f^2)
  _VOM   beide (regels omgewisseld)
  _VKGH / _VGKH / _VOMH  idem, herijkt op vlak bed (120 s): p_cr zo dat het kruiptransport, tempo voortglijden zo dat het glijtransport gelijk is aan _OAL
Referentie _OAL (hoofdmap). Venster 210-240 min, gepaard per zaad.
TOETS V1 (vooraf vastgelegd): de stopregel stuurt de vorm als Sk(variant) - Sk(_OAL) gemiddeld >= 0.2 in absolute waarde, met hetzelfde teken in
>= 3/4 zaden, voor _VKG of _VGK (niet herijkt). Dezelfde regel voor de herijkte runs heet V1h. Anders: binnen deze toets doet de stopregel er niet toe.
Daarnaast (beschrijvend): SI, SIr, L, H, tan i, tan s, migratie v (naast literatuur: veld 1-18, windtunnel 16-36 mm/min; 1983 ~5), kruip- en
glijtransport t.o.v. _OAL (zelfde zaad, zelfde venster), aandeel voortglijden.
Gebruik:  python3 analyse_verplaatsing.py
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
OM = os.environ.get("RUNS", ".")   # release 1.3: all runs in one folder
sys.argv = sys.argv[:1]
s = importlib.util.spec_from_file_location("az", os.path.join(HIER, "analyse_zondersalt.py")); AZ = importlib.util.module_from_spec(s); s.loader.exec_module(AZ)
AZ.VENSTER = (12600, 14400, "210-240 min")
REEKS = [("OAL", "minimaal model", OM), ("VKG", "kruipen met glijregel", OM), ("VGK", "glijden met kruipregel", OM), ("VOM", "beide omgewisseld", OM),
         ("VKGH", "VKG herijkt (p_cr)", OM), ("VGKH", "VGK herijkt (tempo)", OM), ("VOMH", "VOM herijkt", OM)]
MATEN = ("n", "L", "H", "SI", "SIr", "tani", "tans", "Sk", "v")


def transport(map_, naam, z):
    a = np.load(os.path.join(map_, f"c23_z{z}_{naam}.npz")); t = a["t"]; s_ = (t > AZ.VENSTER[0] + 1e-9) & (t <= AZ.VENSTER[1] + 1e-9)
    return float(a["skr"][s_].sum()), float(a["wr"][s_, 1].sum())


def f(x, fm):
    return "     -" if x is None or not np.isfinite(x) else fm.format(x)


if __name__ == "__main__":
    print(__doc__.split("Gebruik")[0])
    R, T = {}, {}
    for naam, oms, m in REEKS:
        zs = AZ.zaden(m, naam)
        R[naam] = AZ.ribbels(m, naam, zs) if zs else {}
        T[naam] = {z: transport(m, naam, z) for z in zs}
    print("Ribbelmaten (gemiddelde over de zaden; prominentie 3 mm, H >= 2.5). Veld 1983: L 107, H 5.1, SI 3.0, SIr 3.17, tan i 0.064, tan s 0.20, v ~5.")
    print(f"  {'reeks':5s} {'':24s} {'zaden':>5s} " + " ".join(f"{k:>6s}" for k in MATEN) + "  kruip/OAL glij/OAL aandeel glijden")
    for naam, oms, m in REEKS:
        r = R[naam]
        if not r: print(f"  {naam:5s} {oms:24s} ontbreekt"); continue
        g = {k: np.nanmean([r[z][k] for z in r]) if any(np.isfinite(r[z][k]) for z in r) else np.nan for k in MATEN}
        zs = [z for z in T[naam] if z in T["OAL"]]
        kr = np.mean([T[naam][z][0] / T["OAL"][z][0] for z in zs]) if zs else np.nan
        gl = np.mean([T[naam][z][1] / T["OAL"][z][1] for z in zs]) if zs else np.nan
        aa = np.mean([T[naam][z][1] / (T[naam][z][0] + T[naam][z][1]) for z in T[naam]])
        print(f"  {naam:5s} {oms:24s} {len(r):5d} " + " ".join(f(g[k], "{:6.3f}" if k in ("tani", "tans") else "{:6.2f}") for k in MATEN)
              + f"  {kr:9.2f} {gl:8.2f} {aa:8.2f}")
    print("\nGepaard per zaad t.o.v. _OAL: Sk-verschil per zaad (271-274), gemiddelde, en toets V1 / V1h.")
    for naam, oms, m in REEKS[1:]:
        zs = [z for z in R[naam] if z in R["OAL"]]
        if not zs: continue
        d = [R[naam][z]["Sk"] - R["OAL"][z]["Sk"] for z in zs]; dm = float(np.mean(d))
        teken = sum(np.sign(x) == np.sign(dm) for x in d)
        ok = abs(dm) >= 0.2 and teken >= 3 and len(zs) == 4
        toets = "V1h" if naam.endswith("H") else "V1"
        dsi = np.mean([R[naam][z]["SI"] - R["OAL"][z]["SI"] for z in zs])
        print(f"  {naam:5s} dSk " + " ".join(f"{x:+.2f}" for x in d) + f"  gem {dm:+.2f} ({teken}/{len(zs)} zelfde teken)  {toets}: {'JA' if ok else 'NEE'}   (dSI gem {dsi:+.2f})")
    print("  V1 is gehaald als _VKG of _VGK 'JA' geeft; V1h idem voor _VKGH of _VGKH.")
