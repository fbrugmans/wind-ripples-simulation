"""Gegevens voor figuur 2-5 van de ESPL-draft (opgeruimd/minimaal model _OAL; 3 dec. 2026; beschrijvend, rekenwijze als de bestaande analyses).
fig2: ontstaan en groei: profielen zaad 271; per venster en zaad golflengte uit het spectrum (analyse_powerspectrum), rms, Sk (analyse_bandfase,
      ruw bed per fase-bin) met nulpunt uit ruis met hetzelfde spectrum (min..max over zaden en 5 sommen x 4 surrogaten), zoals analyse_begin_scheef.py.
fig3: gemiddelde vorm 210-240 min (fase-bins, 4 zaden samen) + ribbels per ribbel (meetregel measure.py) + per zaad.
fig4: per zaad Sk, SI, L, v voor OLPJ/OPS/OPG/OPK/OLP0, venster 90-120 min (analyse_proces.meet).
fig5: profielen op 240 min zaad 271 voor OAL, VKG, VGK, VOM (ontwikkel/verplaatsing) en ZS4, ZS5 (ontwikkel/zondersalt).
Uitvoer figuren/figuren_oal_data.pkl (niet in de repository; opnieuw te rekenen).  Gebruik: python3 figuren/reken_figuren_oal.py [fig2,fig3,fig4,fig5]"""
import os, sys, importlib.util, pickle
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__)); WORT = os.environ.get("RUNS", ".")   # release 1.3: folder with the runs
WIL = sys.argv[1].split(",") if len(sys.argv) > 1 else ["fig2", "fig3", "fig4", "fig5"]
sys.argv = sys.argv[:1]
sys.path.insert(0, HIER); sys.path.insert(0, os.path.dirname(HIER))


def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


BF, PS = laad("analyse_bandfase"), laad("analyse_powerspectrum")
import measure as M
ZADEN = (271, 272, 273, 274); UIT = os.path.join(HIER, "figuren_oal_data.pkl")
D = pickle.load(open(UIT, "rb")) if os.path.exists(UIT) else {}

if "fig2" in WIL:
    rng = np.random.default_rng(29)
    W = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 60), (60, 90), (90, 120), (120, 180), (180, 240)]
    R = dict(W=W, lam={}, rms={}, sk={}, nul=[], lam_alle=[])
    dd = {z: np.load(os.path.join(WORT, f"c23_z{z}_OAL.npz")) for z in ZADEN}
    d = dd[271]; dz = float(d["dz"]); dx = float(d["dx"])
    R["prof_t"] = [0, 1, 2, 4, 10, 30, 240]
    R["prof"] = [d["h0"] * dz if tm == 0 else d["h"][int(np.argmin(abs(d["t"] - tm * 60)))] * dz for tm in R["prof_t"]]
    R["dx"] = dx
    for a, b in W:
        t0, t1 = a * 60.0, b * 60.0
        f, p, n = PS.psd(WORT, "OAL", t0, t1); g = PS.glad_log(f, p); k = (f >= 1 / 600) & (f <= 1 / 20)
        f0 = f[k][np.argmax((f * g)[k])]; BF.F0 = f0; BF.S = 0.46 * f0; R["lam_alle"].append(1 / f0)
        nulw = []
        for z in ZADEN:
            fz, pz, _ = PS.psd(WORT, "OAL", t0, t1, zaden=(z,)); gz = PS.glad_log(fz, pz); kz = (fz >= 1 / 600) & (fz <= 1 / 20)
            R["lam"][(z, a)] = 1 / fz[kz][np.argmax((fz * gz)[kz])]
            dz_ = dd[z]; idx = np.where((dz_["t"] > t0 + 1e-9) & (dz_["t"] <= t1 + 1e-9))[0]
            s = BF.Som(); nul = [BF.Som() for _ in range(5)]; rms = []
            for i in idx:
                h = dz_["h"][i] * dz; s.voeg(h, dx); rms.append(h.std())
                for q in nul:
                    for _ in range(4): q.voeg(BF.surrogaat(h, rng), dx)
            o = s.uit(); R["sk"][(z, a)] = BF.vormmaten(o["pb"], o["hb"])["Sk"]; R["rms"][(z, a)] = float(np.mean(rms))
            nulw += [BF.vormmaten(q.uit()["pb"], q.uit()["hb"])["Sk"] for q in nul]
        R["nul"].append((min(nulw), max(nulw)))
        print("fig2", a, b, f"{1 / f0:.0f} mm", " ".join(f"{R['sk'][(z, a)]:+.2f}" for z in ZADEN), f"nul {min(nulw):+.2f}..{max(nulw):+.2f}", flush=True)
    D["fig2"] = R

if "fig3" in WIL:
    t0, t1 = 12600.0, 14400.0
    f, p, n = PS.psd(WORT, "OAL", t0, t1); g = PS.glad_log(f, p); k = (f >= 1 / 600) & (f <= 1 / 20)
    f0 = f[k][np.argmax((f * g)[k])]; BF.F0 = f0; BF.S = 0.46 * f0
    s = BF.Som(); per = {}
    for z in ZADEN:
        d = np.load(os.path.join(WORT, f"c23_z{z}_OAL.npz")); dx, dz = float(d["dx"]), float(d["dz"]); sz = BF.Som()
        for i in np.where((d["t"] > t0 + 1e-9) & (d["t"] <= t1 + 1e-9))[0]:
            h = d["h"][i] * dz; s.voeg(h, dx); sz.voeg(h, dx)
        oz = sz.uit(); per[z] = (oz["pb"], oz["hb"])
    o = s.uit(); B, nrec, Lb = M.measure(WORT, "OAL", t0, t1)
    D["fig3"] = dict(lam=1 / f0, pb=o["pb"], hb=o["hb"], per=per, B=B, Sk=BF.vormmaten(o["pb"], o["hb"])["Sk"])
    print("fig3", f"lam {1 / f0:.0f}", "Sk", D["fig3"]["Sk"], "ribbels", len(B), "L H I S", B[:, :4].mean(0))

if "fig4" in WIL:
    AP = laad("analyse_proces"); AP.MAP = WORT
    D["fig4"] = {n: AP.meet(n, 5400, 7200) for n, _ in AP.REEKS}
    for n, r in D["fig4"].items(): print("fig4", n, {z: round(r[z]["Sk"], 2) for z in r})

if "fig5" in WIL:
    P = {"OAL": WORT, "VKG": WORT, "VGK": WORT,
         "VOM": WORT, "ZS4": WORT, "ZS5": WORT}
    R = {}
    for n, m in P.items():
        d = np.load(os.path.join(m, f"c23_z271_{n}.npz")); i = int(np.argmin(abs(d["t"] - 14400)))
        R[n] = dict(h=d["h"][i] * float(d["dz"]), dx=float(d["dx"]), t=float(d["t"][i]))
        print("fig5", n, R[n]["t"], R[n]["h"].std())
    D["fig5"] = R

pickle.dump(D, open(UIT, "wb")); print("klaar", UIT)
