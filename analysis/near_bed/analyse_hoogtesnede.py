"""HOOGTESNEDE OP HET MODEL VAN HET ARTIKEL (vooraf vastgelegd 4 dec. 2026, LEESMIJ; startscripts/hoogtesnede.sh).
Vraag: bepaalt het transport dicht bij het bed de scheefheid? Basis _OLPJ (= _OAL zonder plafond, alleen Jackson-Hunt).
  _ZOzz  versnelling op korrels in de lucht alleen onder zz mm; voortglijden en kruipafstand houden hun versnelling
  _ZBzz  versnelling alleen op korrels in de lucht boven zz mm; voortglijden en kruipafstand zonder versnelling
  _ZK    padcontrole (versnelling overal via het rekenpad van de snede)
  Ankers (bestaande runs): _OLPJ overal; _OPS = _ZO bij 0 mm (geen versnelling in de lucht); _OLP0 = _ZB bij oneindig (nergens; 3 zaden).
Maat: Sk (scheefheid uit gekoppelde harmonischen), venster 90-120 min, per zaad (analyse_proces.meet).
Aandeel van de winst f = (Sk_variant - Sk0) / (Sk_OLPJ - Sk0), per zaad gepaard met _OLPJ; Sk0 = gemiddelde Sk van _OLP0 (3 zaden).
Voorwaarde P: |Sk_ZK - Sk_OLPJ| <= 0.15 in >= 3/4 zaden; anders 'geen toets' (padruis te groot).
Toets (snedehoogte 20 mm ~ L/2pi bij L ~137 mm van _OLPJ; buiten de binnenlaag van Jackson & Hunt):
  H1 (titel gesteund):  f(ZO20) >= 0.75 in >= 3/4 zaden  EN  f(ZB20) <= 0.25 in >= 3/4 zaden.
  W  (titel weerlegd):  f(ZB20) >= 0.50 in >= 3/4 zaden.
  Anders: onbeslist. Een variant met minder dan 3 voltooide zaden (stopregel 12 uur): geen toets voor die variant.
Beschrijvend: f_O(z) en f_B(z) voor 0/5/10/20/40 mm/oneindig, f_O + f_B (1 = de hoogtedelen tellen op), hoogte z_1/2 waar f_O 0.5 kruist,
en SI, SIr, L, H, tan i, tan s, v per variant.
Gebruik:  python3 analyse_hoogtesnede.py [map]
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
sys.argv = sys.argv[:1]
s_ = importlib.util.spec_from_file_location("analyse_proces", os.path.join(HIER, "analyse_proces.py"))
AP = importlib.util.module_from_spec(s_); s_.loader.exec_module(AP); AP.MAP = MAP
T0, T1 = 5400, 7200
HOOGTEN = (5, 10, 20, 40)
MATEN = ("Sk", "SI", "SIr", "L", "H", "tani", "tans", "v")


def aantal(xs, voorw):
    xs = [x for x in xs if np.isfinite(x)]
    return sum(voorw(x) for x in xs), len(xs)


if __name__ == "__main__":
    print(__doc__.split("Gebruik")[0])
    namen = ["OLPJ", "ZK", "OPS"] + [f"ZO{z:02d}" for z in HOOGTEN] + [f"ZB{z:02d}" for z in HOOGTEN] + ["OLP0"]
    R = {n: AP.meet(n, T0, T1) for n in namen}
    print(f"Venster 90-120 min\n  {'reeks':6s} {'zaden':>5s} " + " ".join(f"{k:>7s}" for k in MATEN))
    for n in namen:
        if not R[n]: print(f"  {n:6s} ontbreekt / te kort"); continue
        g = {k: np.nanmean([R[n][z][k] for z in R[n]]) for k in MATEN}
        print(f"  {n:6s} {len(R[n]):5d} " + " ".join(f"{g[k]:7.3f}" if k in ("tani", "tans") else f"{g[k]:7.2f}" for k in MATEN))
    if not R["OLPJ"] or not R["OLP0"]: sys.exit("basis of nulpunt ontbreekt")
    sk0 = float(np.mean([R["OLP0"][z]["Sk"] for z in R["OLP0"]]))
    print(f"\nNulpunt Sk0 (OLP0, {len(R['OLP0'])} zaden) = {sk0:+.3f}")

    def fr(n):   # aandeel van de winst per zaad (gepaard met OLPJ)
        return {z: (R[n][z]["Sk"] - sk0) / (R["OLPJ"][z]["Sk"] - sk0) for z in R[n] if z in R["OLPJ"]} if R[n] else {}

    def rij(n, d):
        return " / ".join(f"{d[z]:+.2f}" if z in d else "  -  " for z in AP.ALLE)

    # voorwaarde P
    dK = {z: R["ZK"][z]["Sk"] - R["OLPJ"][z]["Sk"] for z in R["ZK"] if z in R["OLPJ"]} if R["ZK"] else {}
    k, m = aantal(dK.values(), lambda x: abs(x) <= 0.15)
    P = m >= 3 and k >= 3
    if m == 0:   # 4 dec.: _ZK vervallen; MOD_ZC=1000 zonder plafond bit-gelijk aan _OLPJ (V0b in startscripts/hoogtesnede_v0.txt): padruis nul
        v0t = os.path.join(HIER, "hoogtesnede_v0.txt"); P = os.path.exists(v0t) and "V0b GEHAALD" in open(v0t).read()   # release 1.3: record of the V0b check next to this script
        print(f"\nVoorwaarde P vervangen door V0b (MOD_ZC=1000 bit-gelijk aan OLPJ; afwijking 4 dec.): {'GEHAALD' if P else 'NIET GEHAALD'}")
    print(f"\nVoorwaarde P  Sk(ZK) - Sk(OLPJ) per zaad 271/272/273/274: {rij('ZK', dK)}   |.| <= 0.15 in {k}/{m}: {'GEHAALD' if P else 'ONTBREEKT (minder dan 3 zaden)' if m < 3 else 'NIET GEHAALD'}")

    F = {n: fr(n) for n in namen if n not in ("OLP0",)}
    print("\nAandeel van de winst f per zaad 271/272/273/274 (gemiddeld)")
    for n in ["OPS"] + [f"ZO{z:02d}" for z in HOOGTEN] + [f"ZB{z:02d}" for z in HOOGTEN] + ["ZK"]:
        if F.get(n): print(f"  {n:6s} {rij(n, F[n])}   gem {np.mean(list(F[n].values())):+.2f}  ({len(F[n])} zaden)")
        else: print(f"  {n:6s} ontbreekt")

    print("\nToets bij 20 mm")
    o, b = F.get("ZO20", {}), F.get("ZB20", {})
    if not P: print("  GEEN TOETS: voorwaarde P niet gehaald (padruis te groot)")
    elif len(o) < 3 or len(b) < 3: print(f"  GEEN TOETS: te weinig voltooide zaden (ZO20 {len(o)}, ZB20 {len(b)})")
    else:
        ko, mo = aantal(o.values(), lambda x: x >= 0.75); kb, mb = aantal(b.values(), lambda x: x <= 0.25); kw, mw = aantal(b.values(), lambda x: x >= 0.5)
        h1 = ko >= 3 and kb >= 3; w = kw >= 3
        print(f"  f(ZO20) >= 0.75 in {ko}/{mo};  f(ZB20) <= 0.25 in {kb}/{mb};  f(ZB20) >= 0.50 in {kw}/{mw}")
        print("  UITKOMST:", "H1 GEHAALD (titel gesteund)" if h1 else "W: TITEL WEERLEGD" if w else "ONBESLIST")

    print("\nBeschrijvend: f_O(z), f_B(z), f_O + f_B (gemiddeld over de gemeenschappelijke zaden)")
    fo = {0: F.get("OPS", {})}; fo.update({z: F.get(f"ZO{z:02d}", {}) for z in HOOGTEN}); fb = {z: F.get(f"ZB{z:02d}", {}) for z in HOOGTEN}
    for z in (0,) + HOOGTEN:
        mo_ = np.mean(list(fo[z].values())) if fo[z] else np.nan
        mb_ = np.mean(list(fb[z].values())) if z in fb and fb[z] else np.nan
        gz = [q for q in AP.ALLE if q in fo[z] and z in fb and q in fb[z]]
        som = np.mean([fo[z][q] + fb[z][q] for q in gz]) if gz else np.nan
        print(f"  z {z:3d} mm   f_O {mo_:+.2f}   f_B {mb_:+.2f}   f_O + f_B {som:+.2f}")
    zs = [z for z in (0,) + HOOGTEN if fo[z]]; mf = [np.mean(list(fo[z].values())) for z in zs]
    zh = np.nan
    for (za, fa), (zb, fb_) in zip(zip(zs, mf), zip(zs[1:], mf[1:])):
        if (fa - 0.5) * (fb_ - 0.5) <= 0 and fa != fb_:
            la, lb = np.log(max(za, 2.5)), np.log(zb)   # 0 mm als 2.5 mm op de logschaal
            zh = float(np.exp(la + (0.5 - fa) / (fb_ - fa) * (lb - la))); break
    print(f"  z_1/2 (f_O = 0.5, lineair in log z): {zh:.1f} mm" if np.isfinite(zh) else "  z_1/2: f_O kruist 0.5 niet tussen 0 en 40 mm")

    print("\nGepaard variant - OLPJ per zaad 271/272/273/274 (beschrijvend)")
    for n in [f"ZO{z:02d}" for z in HOOGTEN] + [f"ZB{z:02d}" for z in HOOGTEN] + ["ZK"]:
        if not R[n]: continue
        for k in MATEN:
            d = {z: R[n][z][k] - R["OLPJ"][z][k] for z in R[n] if z in R["OLPJ"]}
            fm = "{:+.3f}" if k in ("tani", "tans") else "{:+.2f}"
            print(f"  {n:5s} {k:5s} " + " / ".join(fm.format(d[z]) if z in d else "  -  " for z in AP.ALLE))
