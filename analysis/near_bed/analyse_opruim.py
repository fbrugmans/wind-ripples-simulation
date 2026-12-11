"""OPRUIMPROEF op het geijkte model _TK2 (vastgelegd 26 nov. 2026, LEESMIJ; beschrijvend, geen criteria; oordeel Brugmans op vorm en beweging).

Vraag: welke regels heeft het geijkte model werkelijk nodig? Telkens één regel uit, al het andere gelijk aan _TK2
(productie.py MOD_AB=1 MOD_Z0=0.1 STROOM=1 TOREN=2 PCR=0.1058, u* 0.35, zaden 271-274, 4 uur). Gepaard variant - TK2 per zaad.
_OKT kruipduw met de wind mee ongeacht de richting van de inslag (KRUIP_TERUG=0); _OKA terugkaatsen/wegslaan na inslag tegen de wind in niet gespiegeld (KAATS_TERUG=0);
_OGL geen voortglijden door de wind (WINDROL=0); _ONR geen noodrem op de luchtschuifspanning (TF_BEGRENS=0); _OST wind volgt het bed niet (STROOM=0);
_OEK één korrelklasse, alleen fijn (EEN_KORREL=1). _OUA opstap uit (KB_MM=99), alleen zaad 271: controle dat de opstap in het geijkte model niets doet.
Maten en opmaak als analyse_kruipto2.py; daarna vorm in beweging (analyse_beweging.py, analyse_kamsporen.py PROM 1) met REEKS.
Gebruik:  python3 analyse_opruim.py <map runs>
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np, importlib.util
MAP = sys.argv[1] if len(sys.argv) > 1 else "."; MREF = sys.argv[2] if len(sys.argv) > 2 else MAP
sys.argv = sys.argv[:1]
def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RE = laad("analyse_robuust_e"); AF = RE.AF; ZADEN = RE.ZADEN
REEKS = [("TK2", "geijkt model (referentie)", MAP), ("OKT", "kruipduw altijd met de wind mee", MAP), ("OKA", "terugkaatsen niet gespiegeld", MAP),
         ("OGL", "geen voortglijden", MAP), ("ONR", "geen noodrem", MAP), ("OST", "wind volgt het bed niet", MAP), ("OEK", "een korrelklasse (fijn)", MAP)]
if all(os.path.exists(os.path.join(MAP, f"c23_z{z}_OUA.npz")) for z in ZADEN): REEKS.append(("OUA", "opstap uit", MAP))   # alleen als z271 niet bit-gelijk was
if os.environ.get("OPRUIM2"): REEKS = [REEKS[0], ("OAL", "opgeruimd: alleen voortglijden extra", MAP)]   # 27 nov.: opruim2.sh, alle overbodige regels tegelijk uit
PAREN = tuple((n, "TK2") for n, _, _ in REEKS[1:])
VENSTERS = ((5400, 7200, "90-120 min"), (12600, 14400, "210-240 min"))
VELD = "Veld 1983: L 107, H 5, S 27, SI 2.96, SI per ribbel 3, RI 22, tan i 0.05, tan s 0.20 (per ribbel); migratie van de gemeten ribbels niet gemeten (~5 mm/min = indicatie tijdens initiatie)."


def bedmaten(m, naam, t0, t1):
    """Gemiddeld over 4 zaden: kruip/glij (mm2/min), rolafstand, geblokkeerd, treden, steilste lij en loef over 2 mm, rms, bereik."""
    R = []
    for z in ZADEN:
        d = np.load(os.path.join(m, f"c23_z{z}_{naam}.npz")); k = (d["t"] > t0 + 1e-9) & (d["t"] <= t1 + 1e-9)
        dx, dz = float(d["dx"]), float(d["dz"]); N = d["h"].shape[1]; T = t1 - t0
        skr = d["skr"][k].sum() * 1e3; gl = d["wr"][k, 1].sum() * 1e3; nkr = d["kra"][k].sum(); kb = d["kb"][k].sum(0)
        tr = np.zeros(4); lij = []; loef = []; rms = []; ber = []
        for i in np.where(k)[0][::6]:
            h = d["h"][i].astype(int); s = np.roll(h, -1) - h; a = np.abs(s)
            tr += np.bincount(np.minimum(a, 3), minlength=4)[:4]
            g = (np.roll(h, -5) - h) * dz / (5 * dx); lij.append(np.percentile(-g, 99)); loef.append(np.percentile(g, 99))
            hm = h * dz; rms.append(hm.std()); ber.append(np.ptp(hm))
        R.append([60 * dx * dz * skr / (N * dx * T), 60 * dx * dz * gl / (N * dx * T), skr / max(nkr, 1), kb[1] / max(kb[0], 1),
                  *(tr / tr.sum()), np.mean(lij), np.mean(loef), np.mean(rms), np.max(ber)])
    return np.mean(R, 0)


def zet(t0, t1):
    RE.T0, RE.T1, AF.T0, AF.T1 = t0, t1, t0, t1


if __name__ == "__main__":
    print("Opruimproef op het geijkte model _TK2; 4 zaden 271 / 272 / 273 / 274. Beschrijvend (oordeel Brugmans op vorm en beweging)."); print(VELD); print()
    import subprocess
    a, b = os.path.join(MAP, "c23_z271_TK2.npz"), os.path.join(MAP, "c23_z271_OUA.npz")
    if os.path.exists(b):
        A, B_ = np.load(a), np.load(b); gl = all(np.array_equal(A[x], B_[x]) for x in ("h", "top", "ins", "kr", "t"))
        print(f"Opstap uit (_OUA, zaad 271, 4 uur): bit-gelijk aan _TK2: {gl}" + ("  -> de opstap doet in het geijkte model niets." if gl else "  -> de opstap doet WEL iets: ook zaden 272-274 draaien (zie startscript)."))
    print()
    R = {}
    for t0, t1, lab in VENSTERS:
        zet(t0, t1); print(f"Venster {lab}")
        print(f"{'reeks':5s} {'':34s} {'per m':>5s} {'L':>5s} {'H':>4s} {'S':>4s} {'SI':>5s} {'SIr':>5s} {'RI':>5s} {'tan i':>6s} {'tan s':>6s} {'v':>5s} {'f0':>5s} {'Sk':>6s} {'noodrem':>8s}")
        B = {}
        for naam, oms, m in REEKS:
            fs = [os.path.join(m, f"c23_z{z}_{naam}.npz") for z in ZADEN]
            if not all(os.path.exists(f) for f in fs): print(f"{naam:5s} {oms:34s} ontbreekt"); continue
            if min(float(np.load(f)["t"][-1]) for f in fs) < t1: print(f"{naam:5s} {oms:34s} run te kort voor dit venster"); continue
            B[naam] = bedmaten(m, naam, t0, t1)
            try:
                P = AF.per_zaad(m, naam); sk, f0 = RE.sk_per_zaad(m, naam); R[(naam, lab)] = (P, sk)
                g = {k: np.nanmean([P[z].get(k, np.nan) for z in ZADEN]) for k in AF.MATEN}
                flag = "  GEEN TOETS (< 2 ribbels per m)" if any(P[z]["n"] < 2 for z in ZADEN) else ""
                print(f"{naam:5s} {oms:34s} {g['n']:5.1f} {g['L']:5.0f} {g['H']:4.1f} {g['S']:4.0f} {g['SI']:5.2f} {g['SIr']:5.2f} {g['RI']:5.1f} {g['tani']:6.3f} {g['tans']:6.3f} {g['v']:5.1f}"
                      f" {f0:5.0f} {np.mean(list(sk.values())):+6.2f} {RE.noodrem(m, naam):8.3f}{flag}")
            except Exception as e:
                print(f"{naam:5s} {oms:34s} meetregel faalt ({type(e).__name__}: {e})")
        print(f"  {'reeks':5s} {'kruip':>6s} {'glij':>5s} {'rol mm':>6s} {'geblokt':>7s}   treden 0/1/2/>=3 lagen   {'lij99':>5s} {'loef99':>6s} {'rms':>5s} {'bereik':>6s}   (mm2/min; helling over 2 mm; mm)")
        for naam, b in B.items():
            print(f"  {naam:5s} {b[0]:6.1f} {b[1]:5.1f} {b[2]:6.2f} {b[3]:7.4f}   {b[4]:.3f} / {b[5]:.3f} / {b[6]:.3f} / {b[7]:.4f}   {b[8]:5.2f} {b[9]:6.2f} {b[10]:5.2f} {b[11]:6.1f}")
        for a_, b_ in PAREN:
            if (a_, lab) not in R or (b_, lab) not in R: continue
            print(f"  gepaard {a_} - {b_} per zaad (aantal > 0):")
            P, sk = R[(a_, lab)]; P0, sk0 = R[(b_, lab)]
            for k in ("L", "H", "S", "SIr", "SI", "tani", "tans", "v"):
                d = [P[z].get(k, np.nan) - P0[z].get(k, np.nan) for z in ZADEN]
                print(f"     {k:5s} " + " / ".join(AF.f(x, "{:+.3f}" if k in ('tani', 'tans') else "{:+.2f}") for x in d) + f"   ({sum(1 for x in d if np.isfinite(x) and x > 0)}/4 > 0)")
            d = [sk[z] - sk0[z] for z in ZADEN]; print(f"     Sk    " + " / ".join(f"{x:+.2f}" for x in d) + f"   ({sum(x > 0 for x in d)}/4 > 0)")
        print()
    print("Stilstand van de maat: verandering van 90-120 naar 210-240 min per zaad (%):")
    for naam, oms, m in REEKS:
        a, b = R.get((naam, VENSTERS[0][2])), R.get((naam, VENSTERS[1][2]))
        if not (a and b): continue
        for k in ("L", "H"):
            d = [100 * (b[0][z].get(k, np.nan) / a[0][z].get(k, np.nan) - 1) for z in ZADEN]
            print(f"  {naam:4s} {k}: " + " / ".join(f"{x:+.0f}" for x in d))

    print()
    for sc in ("analyse_beweging.py", "analyse_kamsporen.py"):
        env = dict(os.environ, REEKS=",".join(n for n, _, _ in REEKS), PROM="1.0")
        print(f"--- {sc} (REEKS {env['REEKS']}) ---", flush=True)
        subprocess.run([sys.executable, os.path.join(HIER, sc), MAP], env=env)
