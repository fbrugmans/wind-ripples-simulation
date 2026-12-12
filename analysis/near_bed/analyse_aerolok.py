"""HAALT DE WIND ZELF KORRELS VAN DE KAM? (vooraf vastgelegd 12 dec. 2026, LEESMIJ; beschrijvend, geen criteria; oordeel Brugmans).
Runs (startscripts/aerolok.sh, in ontwikkel/aerolok): _ALV5/_ALV7/_ALV9 vlak bed met plaatselijke opname door de wind vanaf 30 s, tempo 1e5/1e7/1e9;
_ALH9 sinus 143 mm x 12 mm op 30 s, tempo 1e9. Referenties uit de werkmap: _MGV (vlak bed) en _MGH (sinus 12 mm) van maatgrens.sh (zelfde model zonder plaatselijke opname).
Processen: overig, kruipen, glijden, lawine, landen, wegslaan (vertrekken min opname door de wind), wind (opname door de wind, teller AEKOL).
(A) Hoeveel haalt de wind op: opname per run (na 30 s), per venster in korrels per m per min, en het deel binnen +- 2 mm van de kammen (ribbels H >= 2.5 mm).
(B) Vorm en maat 60-120 min per zaad (zoals analyse_proces.py: n/m, Sk, SI, L, H, tan i, tan s, v) en gepaard verschil met de referentie.
(C) Bijdrage aan de hoogteverandering (kam min dal, mm/min) per proces en hoogteklasse, vensters 10-30 en 60-120 min (zoals analyse_maatgrens.py (3)).
(D) Groei van de hoofdband 100-200 mm en de band 200-600 mm per proces (per uur), vensters 1-10, 10-30, 60-120 min (zoals analyse_maatgrens.py (2)).
Gebruik:  python3 analyse_aerolok.py <ontwikkel/aerolok> <werkmap>
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
O, W = sys.argv[1], sys.argv[2]
ZADEN = tuple(int(z) for z in os.environ.get("AL_ZADEN", "271,272,273,274").split(","))
SCH = float(os.environ.get("AL_SCHAAL", "1"))                          # alleen voor proefdraaien op korte runs
# functies van analyse_maatgrens.py (zonder het afdrukdeel)
src = open(os.path.join(HIER, "analyse_maatgrens.py")).read(); src = src[:src.index('print("Wat begrenst')]
MG = {"__file__": os.path.join(HIER, "analyse_maatgrens.py")}; sys.argv = [sys.argv[0], O]; exec(compile(src, "analyse_maatgrens.py", "exec"), MG)
PROC = ["overig", "kruipen", "glijden", "lawine", "landen", "wegslaan", "wind"]; MG["PROC"] = PROC
sp = importlib.util.spec_from_file_location("ap", os.path.join(HIER, "analyse_proces.py"))   # release 1.3.1
AP = importlib.util.module_from_spec(sp); sp.loader.exec_module(AP)
REEKSEN = [("ALV5", "vlak bed, wind 1e5", "MGV"), ("ALV7", "vlak bed, wind 1e7", "MGV"), ("ALV9", "vlak bed, wind 1e9", "MGV"), ("ALH9", "sinus 143 x 12 mm, wind 1e9", "MGH")]


def run7(f):
    R = MG["run"](f); q = np.load(f); dz = R["dz"]
    ae = q["ae"].astype(np.int64) * dz if "ae" in q.files else np.zeros_like(R["P"][:, 0])
    P = np.concatenate([R["P"][:, :5], (R["P"][:, 5] + ae)[:, None], (-ae)[:, None]], axis=1)   # vertrekken = -(weggeslagen + door de wind opgenomen)
    R["P"] = P; R["ae"] = ae / dz; return R


def fm(x, w=6, d=2): return f"{'-':>{w}s}" if x is None or not np.isfinite(x) else f"{x:{w}.{d}f}"


def vorm(m, naam):
    AP.MAP = m; return AP.meet(naam, 3600 * SCH, 7200 * SCH)


print(__doc__.split("Gebruik")[0])
for r, oms, ref in REEKSEN:
    fs = [os.path.join(O, f"c23_z{z}_{r}.npz") for z in ZADEN]; fs = [f for f in fs if os.path.exists(f)]
    if not fs: print(f"_{r}: geen runs\n"); continue
    fr = [os.path.join(W, f"c23_z{z}_{ref}.npz") for z in ZADEN]
    print(f"=== _{r}: {oms}  ({len(fs)} zaden; referentie _{ref})")
    RS = [run7(f) for f in fs]; RR = [run7(f) for f in fr if os.path.exists(f)]; t = RS[0]["t"]
    print("  controle som processen = verandering bed: grootste afwijking per zaad " + " / ".join(str(R["fout"]) for R in RS) + " lagen")
    # (A)
    Lm = RS[0]["N"] * RS[0]["dx"] / 1000
    print(f"  (A) opname door de wind na 30 s per zaad: " + " / ".join(str(int(R["ae"][t > 30 * SCH + 1e-9].sum())) for R in RS) + " korrels")
    for a, b, nv in MG["VENSTERS"]:
        k = (t > a * SCH) & (t <= b * SCH)
        if not k.any(): continue
        per = [R["ae"][k].sum() / Lm / (k.sum() * 30 * SCH / 60) for R in RS]
        print(f"      {nv}: {np.mean(per):.1f} korrels per m per min (zaden {' / '.join(f'{p:.1f}' for p in per)})")
    # deel van de opname rond de kammen (60-120 min): +- 2 mm rond de top van ribbels H >= 2.5 van het gemiddelde bed
    k = np.where((t > 3600 * SCH) & (t <= 7200 * SCH))[0]
    if len(k):
        fr_ = []; fs_ = []
        for R in RS:
            H, N, dx = R["H"], R["N"], R["dx"]; x = np.arange(N) * dx; tk = 0; tz = 0; tb = 0
            for i in k:
                hm = MG["M"].smooth(0.5 * (H[i] + H[i + 1])); hm -= hm.mean(); rip, _, _ = MG["RM"].ripples(x, hm, prom_frac=0.0, prom_min=3.0)
                m = np.zeros(N, bool); mb = np.zeros(N, bool)
                for rr in rip:
                    if rr["H"] < 2.5: continue
                    m[(rr["c"] + np.arange(-MG["ZONE"], MG["ZONE"] + 1)) % N] = True
                    mb[(rr["c"] - np.arange(0, int(round(10 / dx)) + 1)) % N] = True        # bovenloef: 10 mm tot de top
                tk += R["ae"][i][m].sum(); tb += R["ae"][i][mb].sum(); tz += R["ae"][i].sum()
            fr_.append(tk / tz if tz else np.nan); fs_.append(tb / tz if tz else np.nan)
        print(f"      60-120 min: deel binnen +- 2 mm van de top {' / '.join(fm(v, 4, 2) for v in fr_)}; in de bovenste 10 mm van de loef tot de top {' / '.join(fm(v, 4, 2) for v in fs_)}")
    # (B) vorm en maat
    V = vorm(O, r); VR = vorm(W, ref)
    print(f"  (B) vorm en maat 60-120 min ({'n/m':>5s} " + " ".join(f"{m_:>6s}" for m_ in AP.MATEN) + ")")
    for lab, X in ((f"_{r}", V), (f"_{ref}", VR)):
        if X: print(f"      {lab:6s} " + " ".join(fm(np.nanmean([X[z][m_] for z in X]), 6, 3 if m_ in ('tani', 'tans') else 2) for m_ in ("n",) + AP.MATEN))
    zz = [z for z in ZADEN if z in V and z in VR]
    if zz:
        print(f"      verschil gepaard ({len(zz)} zaden; [n zaden > 0]): " + "; ".join(
            f"{m_} {np.mean([V[z][m_] - VR[z][m_] for z in zz]):+.{3 if m_ in ('tani', 'tans') else 2}f} [{sum(V[z][m_] - VR[z][m_] > 0 for z in zz)}]" for m_ in AP.MATEN))
    # (C) kam min dal
    for lab, RX in ((f"_{r}", RS), (f"_{ref}", RR)):
        KD = [MG["kamdal"](R) for R in RX]
        print(f"  (C) {lab}: bijdrage aan de hoogteverandering (kam min dal, mm/min; + = hoger); [n zaden met hetzelfde teken]")
        for a, b, nv in MG["VENSTERS"][1:]:
            k = np.where((t > a * SCH) & (t <= b * SCH))[0]
            if not len(k): continue
            print(f"      venster {nv}   {'klasse':>7s} {'ribbels':>7s} {'som':>8s} " + " ".join(f"{p:>12s}" for p in PROC))
            for h0, h1, kn in MG["HKLAS"]:
                per = []; nr = 0
                for kd in KD:
                    rows = [c for i in k for (hh, ll, c) in kd[i] if h0 <= hh < h1]; nr += len(rows)
                    per.append(np.mean(rows, 0) if rows else np.full(len(PROC), np.nan))
                per = np.array(per); ok = np.isfinite(per[:, 0])
                if not ok.any(): continue
                m_ = per[ok].mean(0); cel = lambda x, xs: f"{x:+7.3f} [{int(np.sum(np.sign(xs) == np.sign(x)))}]"
                print(f"      {'':16s}{kn:>7s} {nr:7d} {per[ok].sum(1).mean():+8.3f} " + " ".join(f"{cel(m_[p], per[ok, p]):>12s}" for p in range(len(PROC))))
    # (D) banden
    for lab, RX in ((f"_{r}", RS), (f"_{ref}", RR)):
        SG = np.array([MG["bandgroei"](R) for R in RX])
        print(f"  (D) {lab}: groei per band (per uur), gemiddelde van de zaden; [n zaden met hetzelfde teken]")
        for a, b, nv in MG["VENSTERS"]:
            k = (t > a * SCH) & (t <= b * SCH)
            if not k.any(): continue
            for bi, (l0, l1) in enumerate(MG["BANDEN"]):
                if (l0, l1) not in ((100, 200), (200, 600)): continue
                v = np.nanmean(SG[:, k, bi, :], axis=1); m_ = v.mean(0); tot = v.sum(1)
                cel = lambda x, xs: f"{x:+7.2f} [{int(np.sum(np.sign(xs) == np.sign(x)))}]"
                print(f"      {nv:>10s} {f'{l0}-{l1}':>8s} {tot.mean():+8.2f} " + " ".join(f"{p}{cel(m_[i], v[:, i])}" for i, p in enumerate(PROC)))
    print()
