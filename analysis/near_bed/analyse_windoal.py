"""WINDPROEF ZONDER PLAFOND OP HET MODEL VAN HET KORTE ARTIKEL _OAL (vastgelegd 29 nov. 2026, LEESMIJ; toetsen P1, P2 vooraf vastgelegd).
Twee bronnen van windversnelling boven hoge punten: J = Jackson-Hunt-storing over de ribbel (MOD_F), P = plafondfactor 107 / (107 - h) (PLAFOND).
2 x 2: _OAL (J + P), _OLW0 (alleen P; MOD_F=0), _OLPJ (alleen J; PLAFOND=0), _OLP0 (geen van beide; MOD_F=0 PLAFOND=0).
Gepaard per zaad tegen _OAL; ter vergelijking _OKW0 (windproef op _OAK, alleen P). Maten als analyse_windoak.py.
Gebruik:  python3 analyse_windoal.py <map runs>
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np, importlib.util
MAP = sys.argv[1] if len(sys.argv) > 1 else "."; MREF = sys.argv[2] if len(sys.argv) > 2 else MAP
sys.argv = sys.argv[:1]
def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RE = laad("analyse_robuust_e"); AF = RE.AF; ZADEN = RE.ZADEN; ALLE = tuple(ZADEN)
REEKS = [("OAL", "opgeruimd model (J + P)", MAP), ("OLW0", "alleen plafond (geen J)", MAP), ("OLPJ", "alleen J (geen plafond)", MAP),
         ("OLP0", "geen versnelling (geen J, geen P)", MAP), ("OKW0", "OAK, alleen plafond", MAP)]
PAREN = (("OLW0", "OAL"), ("OLPJ", "OAL"), ("OLP0", "OAL"), ("OLW0", "OKW0"))
VENSTERS = ((5400, 7200, "90-120 min"), (12600, 14400, "210-240 min"))
VELD = "Veld 1983: L 107, H 5, S 27, SI 2.96, SI per ribbel 3, RI 22, tan i 0.05, tan s 0.20 (per ribbel); migratie van de gemeten ribbels niet gemeten (~5 mm/min = indicatie tijdens initiatie)."


def bedmaten(m, naam, t0, t1, ZADEN=None):
    ZADEN = ZADEN or AF.ZADEN
    """Gemiddeld over 4 zaden: kruip/glij (mm2/min), rolafstand, geblokkeerd, treden, steilste lij en loef over 2 mm, rms, bereik."""
    R = []
    for z in ZADEN:
        d = np.load(os.path.join(m, f"c23_z{z}_{naam}.npz")); k = (d["t"] > t0 + 1e-9) & (d["t"] <= t1 + 1e-9)
        dx, dz = float(d["dx"]), float(d["dz"]); N = d["h"].shape[1]; T = t1 - t0
        skr = d["skr"][k].sum() * 1e3; gl = d["wr"][k, 1].sum() * 1e3; nkr = d["kra"][k].sum(); kb = d["kb"][k].sum(0) if "kb" in d.files else np.array([np.nan, np.nan])
        tr = np.zeros(4); lij = []; loef = []; rms = []; ber = []
        for i in np.where(k)[0][::6]:
            h = d["h"][i].astype(int); s = np.roll(h, -1) - h; a = np.abs(s)
            tr += np.bincount(np.minimum(a, 3), minlength=4)[:4]
            g = (np.roll(h, -5) - h) * dz / (5 * dx); lij.append(np.percentile(-g, 99)); loef.append(np.percentile(g, 99))
            hm = h * dz; rms.append(hm.std()); ber.append(np.ptp(hm))
        R.append([60 * dx * dz * skr / (N * dx * T), 60 * dx * dz * gl / (N * dx * T), skr / max(nkr, 1), kb[1] / max(kb[0], 1) if np.isfinite(kb[0]) else np.nan,
                  *(tr / tr.sum()), np.mean(lij), np.mean(loef), np.mean(rms), np.max(ber)])
    return np.nanmean(R, 0)


def zet(t0, t1):
    RE.T0, RE.T1, AF.T0, AF.T1 = t0, t1, t0, t1


if __name__ == "__main__":
    print("Windproef zonder plafond op _OAL (opgeruimd model); 4 zaden 271 / 272 / 273 / 274. Toetsen P1, P2 (LEESMIJ 29 nov.); rest beschrijvend."); print(VELD); print()
    import subprocess
    print()
    R = {}
    for t0, t1, lab in VENSTERS:
        zet(t0, t1); print(f"Venster {lab}")
        print(f"{'reeks':5s} {'':34s} {'per m':>5s} {'L':>5s} {'H':>4s} {'S':>4s} {'SI':>5s} {'SIr':>5s} {'RI':>5s} {'tan i':>6s} {'tan s':>6s} {'v':>5s} {'f0':>5s} {'Sk':>6s} {'noodrem':>8s}")
        B = {}
        for naam, oms, m in REEKS:
            # zaden met een run die het venster haalt (30 nov.: _OLP0 z272/z274 gestopt, Brugmans); gepaard alleen over gedeelde zaden
            zs = [z for z in ALLE if os.path.exists(os.path.join(m, f"c23_z{z}_{naam}.npz"))
                  and float(np.load(os.path.join(m, f"c23_z{z}_{naam}.npz"))["t"][-1]) >= t1 - 1e-9]
            if len(zs) < 2: print(f"{naam:5s} {oms:34s} run te kort voor dit venster ({len(zs)} zaden)"); continue
            ZADEN = zs; AF.ZADEN = zs; RE.ZADEN = zs; oms = oms if len(zs) == len(ALLE) else f"{oms} [z {','.join(str(z)[-1] for z in zs)}]"
            B[naam] = bedmaten(m, naam, t0, t1, zs)
            try:
                P = AF.per_zaad(m, naam); sk, f0 = RE.sk_per_zaad(m, naam); R[(naam, lab)] = (P, sk, zs)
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
            P, sk, za = R[(a_, lab)]; P0, sk0, zb = R[(b_, lab)]; ZADEN = [z for z in za if z in zb]
            for k in ("L", "H", "S", "SIr", "SI", "tani", "tans", "v"):
                d = [P[z].get(k, np.nan) - P0[z].get(k, np.nan) for z in ZADEN]
                print(f"     {k:5s} " + " / ".join(AF.f(x, "{:+.3f}" if k in ('tani', 'tans') else "{:+.2f}") for x in d) + f"   ({sum(1 for x in d if np.isfinite(x) and x > 0)}/{len(d)} > 0)")
            d = [sk[z] - sk0[z] for z in ZADEN]; print(f"     Sk    " + " / ".join(f"{x:+.2f}" for x in d) + f"   ({sum(x > 0 for x in d)}/{len(d)} > 0)")
        print()
    print("Stilstand van de maat: verandering van 90-120 naar 210-240 min per zaad (%):")
    for naam, oms, m in REEKS:
        a, b = R.get((naam, VENSTERS[0][2])), R.get((naam, VENSTERS[1][2]))
        if not (a and b): continue
        ZADEN = [z for z in a[2] if z in b[2]]
        for k in ("L", "H"):
            d = [100 * (b[0][z].get(k, np.nan) / a[0][z].get(k, np.nan) - 1) for z in ZADEN]
            print(f"  {naam:4s} {k}: " + " / ".join(f"{x:+.0f}" for x in d))

    print()
    for sc in ("analyse_beweging.py", "analyse_kamsporen.py"):
        env = dict(os.environ, REEKS=",".join(n for n, _, _ in REEKS), PROM="1.0")
        print(f"--- {sc} (REEKS {env['REEKS']}) ---", flush=True)
        subprocess.run([sys.executable, os.path.join(HIER, sc), MAP], env=env)
