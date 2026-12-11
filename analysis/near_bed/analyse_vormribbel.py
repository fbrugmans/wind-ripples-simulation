"""VORMBEHOUD PER RIBBEL (vastgelegd 27 nov. 2026, LEESMIJ; beschrijvend, achteraf op bestaande runs).
Waarom: tau1/2 van analyse_beweging.py schuift het hele bed als één geheel en meet daardoor vooral het uiteenlopen van het patroon.
Hier krijgt elke kam zijn eigen verschuiving.
Per run: bed gefilterd (40-300 mm); v (2 min) en L (spectrumpiek) als analyse_beweging.py. Begintijden elke 10 min, 60-180 min; alle kammen (prominentie >= 1 mm, >= 50 mm uiteen).
Venster per kam: -0.65 L .. +0.5 L (wind van links naar rechts). Na dt de verschuiving binnen v dt +- L/4 met de hoogste correlatie: r en s.
Rc(dt) = gemiddelde r; tau_0.8 = tijd waarop Rc door 0.8 gaat; afgelegd_0.8 = v tau_0.8 / L; spreiding eigen snelheid; aandeel op de rand van het zoekgebied.
Gebruik:  python3 analyse_vormribbel.py [REEKS=naam,naam,...]   (standaard SR0,OP8,TO2,TK2,TK4,TK6)
"""
import os, sys, numpy as np
from scipy.signal import find_peaks
W = os.path.dirname(os.path.abspath(__file__)); M = os.environ.get("RUNS", ".")   # release 1.3: folder with the runs
ZADEN = (271, 272, 273, 274); DTS = np.array([2, 4, 8, 16, 32, 64]); T0, T1 = 3600, 14400
OMS = dict(SR0="basismodel", OP8="opstap 0.8 mm", TO2="wandhoogte 2 lagen, kruipen x1", TK2="geijkt model, kruipen x1/2", TK4="kruipen x1/4", TK6="kruipen x1/6",
           OKT="kruipduw met de wind mee", OKA="kaatsen niet gespiegeld", OGL="geen voortglijden", ONR="geen noodrem", OST="geen stroomlijnen", OEK="een korrelklasse",
           TW0="geen windversnelling", TZ10="versnelling alleen onder 10 mm", OAL="opgeruimd: alleen voortglijden extra", OAK="opgeruimd + kruipduw", OKW0="OAK zonder windversnelling", OKZ10="OAK, versnelling alleen onder 10 mm", OLW0="OAL alleen plafond", OLPJ="OAL alleen Jackson-Hunt", OLP0="OAL zonder versnelling")
def pad(naam, z):
    for m in (W, M):
        f = os.path.join(m, f"c23_z{z}_{naam}.npz")
        if os.path.exists(f): return f
xc = lambda a, b: np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), len(a)) / (len(a) * a.std() * b.std())

def run(f):
    d = np.load(f); t = d["t"]; dx = float(d["dx"]); dz = float(d["dz"])
    if t[-1] < T1 - 1: return None
    k = (t >= T0 - 1) & (t <= T1 + 1); hh = d["h"][k] * dz; tt = t[k]; dt = tt[1] - tt[0]; n = hh.shape[1]; kk = np.fft.rfftfreq(n, dx)
    F = np.fft.rfft(hh - hh.mean(1, keepdims=True), axis=1); F[:, kk < 1 / 300.] = 0; F[:, kk > 1 / 40.] = 0; h = np.fft.irfft(F, n, axis=1)
    j = int(round(120 / dt)); sh = []
    for i in range(0, len(h) - j, 4):
        c = xc(h[i], h[i + j]); s = np.argmax(c); sh.append(s if s < len(c) // 2 else s - len(c))
    v = np.median(sh) * dx / (j * dt) * 60
    P = (np.abs(np.fft.rfft(h, axis=1)) ** 2).mean(0); L = 1 / kk[np.argmax(P[1:]) + 1]
    rel = np.arange(-int(0.65 * L / dx), int(0.5 * L / dx) + 1); w = int(L / 4 / dx)
    R = {D: [] for D in DTS}; S = {D: [] for D in DTS}; RAND = {D: 0 for D in DTS}
    for ts in range(3600, 10800 + 1, 600):
        i = int(np.argmin(np.abs(tt - ts))); a = h[i]; pk, _ = find_peaks(a, prominence=1.0, distance=int(50 / dx))
        for D in DTS:
            j = i + int(round(D * 60 / dt))
            if j >= len(h): continue
            b = h[j]; s0 = int(round(v * D / dx)); ss = np.arange(s0 - w, s0 + w + 1)
            for p in pk:
                A = a[(p + rel) % n]; A = A - A.mean()
                B = b[(p + ss[:, None] + rel[None, :]) % n]; B = B - B.mean(1, keepdims=True)
                r = (B @ A) / np.sqrt((A @ A) * (B * B).sum(1)); q = int(np.argmax(r))
                R[D].append(r[q]); S[D].append(ss[q] * dx); RAND[D] += q in (0, len(ss) - 1)
    Rc = np.array([np.mean(R[D]) for D in DTS]); vs = np.array([np.std(np.array(S[D]) / D) for D in DTS]); ps16 = np.std(S[16])
    rand = np.array([RAND[D] / max(len(R[D]), 1) for D in DTS])
    return v, L, Rc, vs, ps16, rand

def tau(C, g):
    i = np.where(C < g)[0]
    if not len(i): return np.inf
    if i[0] == 0: return np.nan
    return float(np.exp(np.interp(g, [C[i[0]], C[i[0] - 1]], [np.log(DTS[i[0]]), np.log(DTS[i[0] - 1])])))

if __name__ == "__main__":
    reeks = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("REEKS=")]
    reeks = reeks[0].split(",") if reeks else ["SR0", "OP8", "TO2", "TK2", "TK4", "TK6"]
    print("Vormbehoud per ribbel (analyse_vormribbel.py; vastgelegd 27 nov. 2026; beschrijvend). Venster per kam -0.65 L .. +0.5 L; eigen verschuiving binnen v dt +- L/4.")
    print("Rc(dt) = gemiddelde beste overeenkomst van een ribbel met zichzelf na dt (1 = alleen verschoven); 4 zaden 271-274, begintijden 60-180 min.")
    print(f"{'reeks':5s} {'':30s} {'z':>2s} {'v':>5s} {'L':>4s}  Rc na " + " ".join(f"{D:>5g}" for D in DTS) + f"  {'tau0.8':>6s} {'afgel.':>6s}  sd v(16) pos(16) /L  rand(16)")
    for naam in reeks:
        rows = [(z, run(pad(naam, z))) for z in ZADEN if pad(naam, z)]; rows = [(z, r) for z, r in rows if r is not None]
        if not rows: print(f"{naam:5s} geen volledige runs"); continue
        for z, (v, L, Rc, vs, ps, rand) in rows:
            t8 = tau(Rc, 0.8)
            print(f"{naam:5s} {OMS.get(naam, ''):30s} {z - 270:2d} {v:5.1f} {L:4.0f}       " + " ".join(f"{x:5.2f}" for x in Rc)
                  + f"  {t8:6.1f} {v * t8 / L:6.2f}  {vs[3]:5.2f} {ps:5.1f} {ps / L:4.2f}  {rand[3]:.2f}")
        v = np.mean([r[0] for _, r in rows]); L = np.mean([r[1] for _, r in rows]); Rc = np.mean([r[2] for _, r in rows], 0); vs = np.mean([r[3] for _, r in rows], 0)
        ps = np.mean([r[4] for _, r in rows]); rand = np.mean([r[5] for _, r in rows], 0); t8 = tau(Rc, 0.8)
        print(f"{naam:5s} {'  gemiddeld (' + str(len(rows)) + ' zaden)':30s} {'':2s} {v:5.1f} {L:4.0f}       " + " ".join(f"{x:5.2f}" for x in Rc)
              + f"  {t8:6.1f} {v * t8 / L:6.2f}  {vs[3]:5.2f} {ps:5.1f} {ps / L:4.2f}  {rand[3]:.2f}")
        print(f"{'':5s} {'  sd eigen snelheid per dt':30s} {'':13s}" + " ".join(f"{x:5.2f}" for x in vs) + "   (mm/min)")
        print()
