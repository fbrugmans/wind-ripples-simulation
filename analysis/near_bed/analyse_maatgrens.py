"""WAT BEGRENST HOOGTE EN LENGTE VAN DE RIBBELS IN _OAL? (vooraf vastgelegd 11 dec. 2026, LEESMIJ; beschrijvend, geen criteria; oordeel Brugmans).
Runs (startscripts/maatgrens.sh): _MGV vlak bed; _MG69/_MG143/_MG268 sinus van 69/143/268 mm, hoogte 6 mm, opgelegd op 30 s; _MGH sinus 143 mm, hoogte 12 mm;
alle 2 uur, opname 30 s, zaden 271-274, teller GPKOL (per opname en kolom weggehaald en neergelegd per proces).
Processen: overig, kruipen (na inslag), glijden (voortglijden door de wind), lawine, landen, vertrekken (wegslaan en opname door de wind).
(1) Verloop: piek van f P van het over de zaden gemiddelde spectrum, rms, en de meetregel van het artikel (measure.py: per m, L, H) op vaste tijden.
(2) Groei per golflengteband (lambda 20-50 / 50-100 / 100-200 / 200-600 mm) en proces: per opname-interval van 30 s
    sigma_p = sum_k Re(P_k conj(Hm_k)) / sum_k |Hm_k|^2 / dt (P = netto bedverandering door het proces, Hm = gemiddelde van het bed aan begin en eind van het interval);
    de som over de processen is per interval exact (A1^2 - A0^2) / (2 Am^2 dt). Gemiddeld over de intervallen van een venster, per uur; gemiddelde van de zaden.
    Vensters 1-10, 10-30, 60-120 min. Positief = het proces laat die band groeien, negatief = het proces breekt hem af.
(3) Bijdrage per proces aan de hoogteverandering van een ribbel: per interval de ribbels (H >= 2.5 mm) van het gemiddelde bed (glad 2 mm, prominentie 3 mm);
    netto per proces op de kam (top +- 2 mm) min in het dal (laagste punt +- 2 mm), in mm/min; voor een ribbel die onveranderd verschuift is dat 0.
    Per hoogteklasse H < 5, 5-7, >= 7 mm en alle; venster 60-120 min (en 10-30 min). Positief = het proces maakt de ribbel hoger.
Controle: per run de grootste afwijking tussen de som van de processen en de verandering van het bed (moet 0 zijn; bij de sinusruns na aftrek van de sinus).
Gebruik:  python3 analyse_maatgrens.py <map met runs>
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))   # release 1.3.1: analysis/measure.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HIER)), "model"))   # release 1.3.1: model/ripple_measure.py
import measure as M, ripple_measure as RM
s = importlib.util.spec_from_file_location("ps", os.path.join(HIER, "analyse_powerspectrum.py")); PS = importlib.util.module_from_spec(s); s.loader.exec_module(PS)
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
SCH = float(os.environ.get("MG_SCHAAL", "1"))                       # alleen voor het proefdraaien op korte runs (tijden x SCH)
ZADEN = tuple(int(z) for z in os.environ.get("MG_ZADEN", "271,272,273,274").split(","))
REEKSEN = [tuple(r.split(":")) for r in os.environ.get("MG_REEKSEN", "MGV:vlak bed,MG69:sinus 69 mm x 6 mm,MG143:sinus 143 mm x 6 mm,"
           "MG268:sinus 268 mm x 6 mm,MGH:sinus 143 mm x 12 mm").split(",")]
PROC = ["overig", "kruipen", "glijden", "lawine", "landen", "vertrekken"]
BANDEN = [(20, 50), (50, 100), (100, 200), (200, 600)]
VENSTERS = [(60, 600, "1-10 min"), (600, 1800, "10-30 min"), (3600, 7200, "60-120 min")]
TIJDEN = [60, 120, 300, 600, 1200, 1800, 3600, 5400, 7200]
HKLAS = [(2.5, 5, "H < 5"), (5, 7, "H 5-7"), (7, 99, "H >= 7"), (2.5, 99, "alle")]
ZONE = 5                                                               # kolommen (2 mm) rond kam en dal


def piek(f, p):
    g = PS.glad_log(f, p); lam = 1 / f; k = (lam >= 20) & (lam <= 600); return lam[np.where(k)[0][np.argmax((f * g)[k])]]


def run(f):
    q = np.load(f); dx, dz = float(q["dx"]), float(q["dz"]); t = q["t"].astype(float)
    H = np.concatenate([q["h0"][None], q["h"]]).astype(np.int64); G = q["gp"].astype(np.int64)
    P = G[:, 1::2, :] - G[:, 0::2, :]                                  # (intervallen, 6, N) netto lagen per proces
    D = np.diff(H, axis=0)
    sp = None
    if "sin_t" in q.files:
        k = int(np.where(t >= float(q["sin_t"]) + 1e-9)[0][0]); sp = k
        D[k] -= q["sin_na"].astype(np.int64) - q["sin_voor"].astype(np.int64)
    fout = int(np.abs(P.sum(1) - D).max())
    return dict(t=t, H=H * dz, P=P * dz, dx=dx, dz=dz, fout=fout, sprong=sp, N=H.shape[1])


def bandgroei(R):
    """per interval i (tussen opname i en i+1 van H, dus t_eind = t[i]) en band: sigma per proces (per uur)"""
    H, P, N, dx = R["H"], R["P"], R["N"], R["dx"]; tt = np.concatenate([[0.0], R["t"]]); dt = np.diff(tt) / 3600
    F = np.fft.rfft(H - H.mean(1, keepdims=True), axis=1)[:, 1:N // 2 + 1]; lam = N * dx / np.arange(1, N // 2 + 1)
    FP = np.fft.rfft(P, axis=2)[:, :, 1:N // 2 + 1]
    S = np.full((len(dt), len(BANDEN), len(PROC)), np.nan)
    for b, (a, c) in enumerate(BANDEN):
        k = (lam >= a) & (lam < c)
        for i in range(len(dt)):
            if R["sprong"] is not None and i == R["sprong"]: continue
            Hm = 0.5 * (F[i, k] + F[i + 1, k]); n2 = (np.abs(Hm) ** 2).sum()
            S[i, b] = (FP[i, :, k] * np.conj(Hm)[:, None]).real.sum(0) / n2 / dt[i]
    return S


def kamdal(R):
    """per interval: lijst (H, netto per proces op de kam min in het dal in mm/min) voor de ribbels van het gemiddelde bed"""
    H, P, dx, N = R["H"], R["P"], R["dx"], R["N"]; tt = np.concatenate([[0.0], R["t"]]); x = np.arange(N) * dx; uit = []
    for i in range(len(tt) - 1):
        if R["sprong"] is not None and i == R["sprong"]: uit.append([]); continue
        hm = M.smooth(0.5 * (H[i] + H[i + 1])); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=3.0)
        dtm = (tt[i + 1] - tt[i]) / 60; lst = []
        for r in rip:
            if r["H"] < 2.5: continue
            kz = (r["c"] + np.arange(-ZONE, ZONE + 1)) % N; dzn = (r["t"] + np.arange(-ZONE, ZONE + 1)) % N
            lst.append((r["H"], r["L"], (P[i][:, kz].mean(1) - P[i][:, dzn].mean(1)) / dtm))
        uit.append(lst)
    return uit


def fm(x, w=6, d=2): return f"{'-':>{w}s}" if x is None or not np.isfinite(x) else f"{x:{w}.{d}f}"


print("Wat begrenst hoogte en lengte van de ribbels in het minimale model _OAL (LEESMIJ 11 dec.; beschrijvend).")
print("Processen: " + ", ".join(PROC) + ". Zaden " + " / ".join(map(str, ZADEN)) + (f"  [PROEF: tijden x {SCH:g}]" if SCH != 1 else "") + "\n")
for r, oms in REEKSEN:
    fs = [os.path.join(MAP, f"c23_z{z}_{r}.npz") for z in ZADEN]; fs = [f for f in fs if os.path.exists(f)]
    if not fs: print(f"_{r}: geen runs\n"); continue
    print(f"=== _{r}: {oms}  ({len(fs)} zaden)")
    RS = [run(f) for f in fs]; t = RS[0]["t"]
    print("  controle som processen = verandering bed: grootste afwijking per zaad " + " / ".join(str(R["fout"]) for R in RS) + " lagen")
    # (1) verloop
    print(f"  (1) {'t min':>6s} {'piek':>5s} {'rms':>5s} {'per m':>5s} {'L':>5s} {'H':>5s}")
    for tv in TIJDEN:
        tv *= SCH; i = np.where(np.abs(t - tv) < 1e-6)[0]
        if not len(i): continue
        i = i[0]; Pm = []; rms = []
        for R in RS:
            h = R["H"][i + 1]; h = h - h.mean(); p = np.abs(np.fft.rfft(h)[1:]) ** 2; Pm.append(p); rms.append(h.std())
        f_ = np.fft.rfftfreq(RS[0]["N"], d=RS[0]["dx"])[1:]; pk = piek(f_, np.mean(Pm, 0))
        A, nrec, Lb = M.measure(MAP, r, tv - min(150 * SCH, tv / 2), tv) if SCH == 1 else (np.zeros((0, 5)), 0, None)
        nm = len(A) / nrec / (Lb / 1000) if nrec else np.nan
        print(f"      {tv / 60:6.2f} {pk:5.0f} {np.mean(rms):5.2f} {fm(nm, 5, 1)} {fm(A[:, 0].mean() if len(A) else np.nan, 5, 0)} {fm(A[:, 1].mean() if len(A) else np.nan, 5, 1)}")
    # (2) groei per band en proces
    SG = np.array([bandgroei(R) for R in RS])                         # (zaden, intervallen, banden, processen)
    te = t                                                             # eindtijd van interval i
    print("  (2) groei per band (per uur; + = groei, - = afbraak), gemiddelde van de zaden; [n zaden met hetzelfde teken als het gemiddelde]")
    for a, b, nv in VENSTERS:
        k = (te > a * SCH) & (te <= b * SCH)
        if not k.any(): continue
        print(f"      venster {nv}")
        print(f"      {'band mm':>9s} {'totaal':>8s} " + " ".join(f"{p:>12s}" for p in PROC))
        for bi, (l0, l1) in enumerate(BANDEN):
            v = np.nanmean(SG[:, k, bi, :], axis=1); m = v.mean(0); tot = v.sum(1)
            cel = lambda x, xs: f"{x:+7.2f} [{int(np.sum(np.sign(xs) == np.sign(x)))}]"
            print(f"      {f'{l0}-{l1}':>9s} {tot.mean():+8.2f} " + " ".join(f"{cel(m[p], v[:, p]):>12s}" for p in range(len(PROC))))
    # (3) kam min dal
    KD = [kamdal(R) for R in RS]
    print("  (3) bijdrage aan de hoogteverandering (netto kam min dal, mm/min; + = hoger), gemiddelde van de ribbels per zaad, dan van de zaden; [n zaden met hetzelfde teken]")
    for a, b, nv in VENSTERS[1:]:
        k = np.where((te > a * SCH) & (te <= b * SCH))[0]
        if not len(k): continue
        print(f"      venster {nv}")
        print(f"      {'klasse':>7s} {'ribbels':>7s} {'som':>8s} " + " ".join(f"{p:>12s}" for p in PROC))
        for h0, h1, kn in HKLAS:
            per = []; nr = 0
            for kd in KD:
                rows = [c for i in k for (hh, ll, c) in kd[i] if h0 <= hh < h1]; nr += len(rows)
                per.append(np.mean(rows, 0) if rows else np.full(len(PROC), np.nan))
            per = np.array(per); ok = np.isfinite(per[:, 0])
            if not ok.any(): print(f"      {kn:>7s} {0:7d}"); continue
            m = per[ok].mean(0); cel = lambda x, xs: f"{x:+7.3f} [{int(np.sum(np.sign(xs) == np.sign(x)))}]"
            print(f"      {kn:>7s} {nr:7d} {per[ok].sum(1).mean():+8.3f} " + " ".join(f"{cel(m[p], per[ok, p]):>12s}" for p in range(len(PROC))))
    print()
