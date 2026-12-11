"""HARMONICA-EFFECT EN SNELHEID TEGEN HOOGTE (vastgelegd 27 nov. 2026, LEESMIJ; voorstel Brugmans; beschrijvend, bestaande runs).
Kammen elke 30 s in het gefilterde bed (40-300 mm; prominentie >= 1 mm, >= 50 mm uiteen), gekoppeld tot sporen (dichtst bij x + v 30 s, binnen -10..+30 mm van x), sporen >= 30 min.
Harmonica: afstand g(t) tussen buurkammen; D(tau) = rms(g(t+tau) - g(t)); terugdrijven = helling van g(t+8 min) - g(t) tegen g(t) - gemiddelde g van het paar.
Snelheid tegen hoogte: stukken van 10 min per spoor, snelheid en hoogte gedeeld door het gemiddelde van alle kammen in hetzelfde tijdvak; helling log-log en Spearman.
Wind van links naar rechts (langs de positieve x-as). Gebruik: python3 analyse_harmonica.py [REEKS=TK2,SR0,TO2]
"""
import os, sys, numpy as np
from scipy.signal import find_peaks
from scipy.stats import spearmanr
W = os.path.dirname(os.path.abspath(__file__)); M = os.environ.get("RUNS", ".")   # release 1.3: folder with the runs
ZADEN = (271, 272, 273, 274); T0, T1 = 3600, 14400; TAUS = (1, 2, 4, 8, 16, 32, 64)
OMS = dict(OAL="opgeruimd model", TK2="geijkt model", SR0="basismodel", TO2="wandhoogte 2 lagen, kruipen x1", TK4="kruipen x1/4", TK6="kruipen x1/6")
def pad(n, z):
    for m in (W, M):
        f = os.path.join(m, f"c23_z{z}_{n}.npz")
        if os.path.exists(f): return f

def sporen(f):
    d = np.load(f); t = d["t"]; dx = float(d["dx"]); k = (t >= T0 - 1) & (t <= T1 + 1)
    hh = d["h"][k] * float(d["dz"]); tt = t[k]; dt = tt[1] - tt[0]; n = hh.shape[1]; Ld = n * dx; kk = np.fft.rfftfreq(n, dx)
    F = np.fft.rfft(hh - hh.mean(1, keepdims=True), axis=1); F[:, kk < 1 / 300.] = 0; F[:, kk > 1 / 40.] = 0; h = np.fft.irfft(F, n, axis=1)
    j = int(round(120 / dt)); sh = []
    xc = lambda a, b: np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), len(a))
    for i in range(0, len(h) - j, 4):
        c = xc(h[i], h[i + j]); s = np.argmax(c); sh.append(s if s < len(c) // 2 else s - len(c))
    v = np.median(sh) * dx / (j * dt)          # mm/s
    P = (np.abs(np.fft.rfft(h, axis=1)) ** 2).mean(0); L = 1 / kk[np.argmax(P[1:]) + 1]
    # kammen en volgen als analyse_kamsporen.py (27 nov.: eerste versie met -10..+30 mm en >= 50 mm uiteen brak sporen te vaak af):
    # toppen met prominentie >= 1 mm (periodiek), een kam op x wordt de vrije kam die het dichtst bij x + v dt ligt, binnen 0.3 L.
    wrapd = lambda d_, Ld_: (d_ + Ld_ / 2) % Ld_ - Ld_ / 2
    pk = []
    for i in range(len(h)):
        hh2 = np.concatenate([h[i], h[i]]); p, pr = find_peaks(hh2, prominence=1.0); m_ = (p >= n // 2) & (p < n // 2 + n)
        pk.append(((p[m_] % n) * dx, pr["prominences"][m_]))
    klaar, open_ = [], []
    for i, (xs, Hs) in enumerate(pk):
        vrij = np.ones(len(xs), bool); nieuw = []
        for rec in open_:
            x0 = rec["x"][max(rec["x"])]; verw = x0 + v * dt
            if len(xs) == 0: klaar.append(rec); continue
            dd = np.abs(wrapd(xs - verw % Ld, Ld)); dd[~vrij] = np.inf; q = int(np.argmin(dd))
            if dd[q] < 0.3 * L:
                vrij[q] = False; rec["x"][i] = verw + wrapd(xs[q] - verw % Ld, Ld); rec["H"][i] = Hs[q]; nieuw.append(rec)
            else: klaar.append(rec)
        for q in np.where(vrij)[0]: nieuw.append(dict(x={i: xs[q]}, H={i: Hs[q]}))
        open_ = nieuw
    klaar += open_
    lang = [dict(r["x"]) for r in klaar if len(r["x"]) * dt >= 1800]
    HH = [dict(r["H"]) for r in klaar if len(r["x"]) * dt >= 1800]
    return dict(h=h, tt=tt, dt=dt, dx=dx, n=n, Ld=Ld, v=v * 60, L=L, sp=lang, HH=HH)

def harmonica(S):
    dt, Ld, sp = S["dt"], S["Ld"], S["sp"]
    # buurparen: voor elk tijdstip de sporen geordend naar positie; paar = twee aangrenzende sporen
    pos = {}
    for k_, r in enumerate(sp):
        for i, x in r.items(): pos.setdefault(i, []).append((x % Ld, k_, x))
    paren = {}
    for i, lst in pos.items():
        lst.sort()
        for a, b in zip(lst, lst[1:] + lst[:1]):
            g = (b[0] - a[0]) % Ld
            if g > 0: paren.setdefault((a[1], b[1]), {})[i] = g
    D = {tau: [] for tau in TAUS}; dg = []; dev = []; G = []
    for (a, b), r in paren.items():
        if len(r) * dt < 1800: continue
        ii = np.array(sorted(r)); g = np.array([r[i] for i in ii]); G.append(g.mean())
        for tau in TAUS:
            m = int(round(tau * 60 / dt)); idx = {i: q for q, i in enumerate(ii)}
            D[tau] += [(r[i + m] - r[i]) for i in ii if i + m in idx]
        m = int(round(8 * 60 / dt)); gm = g.mean()
        for i in ii:
            if i + m in r: dg.append(r[i + m] - r[i]); dev.append(r[i] - gm)
    Dr = {tau: np.sqrt(np.mean(np.square(D[tau]))) if D[tau] else np.nan for tau in TAUS}
    helling = np.polyfit(dev, dg, 1)[0] if len(dev) > 10 else np.nan
    return Dr, helling, len([1 for r in paren.values() if len(r) * dt >= 1800]), np.mean(G) if G else np.nan

def snelheid_hoogte(S):
    h, dt, dx, n, sp = S["h"], S["dt"], S["dx"], S["n"], S["sp"]; m = int(round(600 / dt))
    rows = []   # (tijdvak, snelheid, hoogte = prominentie van de kam, gemiddeld over het stuk)
    for r, Hr in zip(sp, S["HH"]):
        ii = sorted(r)
        for s0 in range(0, len(ii) - m, m):
            a, b = ii[s0], ii[s0 + m]
            if b - a != m: continue
            rows.append((a // m, (r[b] - r[a]) / (m * dt) * 60, np.mean([Hr[i] for i in ii[s0:s0 + m + 1]])))
    R = np.array(rows); out = []
    for tv in np.unique(R[:, 0]):
        q = R[:, 0] == tv
        if q.sum() < 4: continue
        out += list(zip(R[q, 1] / R[q, 1].mean(), R[q, 2] / R[q, 2].mean()))
    o = np.array(out); ok = (o[:, 0] > 0) & (o[:, 1] > 0)
    o = o[ok]; sl = np.polyfit(np.log(o[:, 1]), np.log(o[:, 0]), 1)[0]; rho = spearmanr(o[:, 1], o[:, 0]).statistic
    cv = np.std(o[:, 0])
    return sl, rho, len(o), cv

if __name__ == "__main__":
    reeks = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("REEKS=")]
    reeks = reeks[0].split(",") if reeks else ["TK2", "SR0", "TO2"]
    print("Harmonica-effect en snelheid tegen hoogte (analyse_harmonica.py; vastgelegd 27 nov. 2026; beschrijvend). 60-240 min, 4 zaden. Wind van links naar rechts.")
    print("D(tau) = rms verandering van de afstand tussen buurkammen na tau (mm; tussen haakjes / L). Terugdrijven: helling van g(t+8) - g(t) tegen g(t) - gemiddelde (< 0 = terug).")
    print("Snelheid tegen hoogte: helling log v tegen log H (gelijke zandstroom over de kam: -1), Spearman rho, CV snelheid over 10 min; v en H gedeeld door het gemiddelde van dat tijdvak.")
    for naam in reeks:
        print(f"\n{naam} ({OMS.get(naam, '')})")
        for z in ZADEN:
            f = pad(naam, z)
            if not f: continue
            S = sporen(f); Dr, hel, np_, G = harmonica(S); sl, rho, nn, cv = snelheid_hoogte(S)
            print(f"  z{z}: v {S['v']:.1f} mm/min, L {S['L']:.0f}, sporen >= 30 min {len(S['sp'])}, buurparen {np_}, gem. afstand {G:.0f} mm")
            print("     D(tau): " + "  ".join(f"{tau}:{Dr[tau]:.1f} ({Dr[tau] / S['L']:.2f})" for tau in TAUS) + f"   terugdrijven {hel:+.2f}")
            print(f"     snelheid-hoogte: helling {sl:+.2f}, rho {rho:+.2f}, n {nn}, CV snelheid {cv:.2f}")
