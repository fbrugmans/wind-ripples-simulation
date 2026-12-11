"""analyse_kamsporen.py (25 nov. 2026; beschrijvend, achteraf; verzoek Brugmans): snelheidsspreiding tussen ribbels en samensmeltingen.
Profiel gefilterd op golflengten 40-300 mm; kammen = toppen met prominentie >= PROM mm (find_peaks), elke 30 s, 60-240 min.
Volgen: een kam op x wordt de kam die het dichtst bij x + v dt ligt, binnen 0.3 L (v, L uit het hele domein, als analyse_beweging.py).
Spoor = keten van gevolgde kammen; sporen korter dan 2 min tellen niet (flikkeren van zwakke toppen).
Snelheid per spoor per 10 min (verschuiving / 10 min); spreiding = sd / gemiddelde (CV) over alle stukken van 10 min.
Verdwijnen: een spoor (>= 5 min) eindigt; 'samengesmolten' als binnen 1 min daarna een buurkam binnen 0.6 L (ervoor of erachter) doorloopt; anders 'uitgedoofd'.
Ontstaan: een spoor begint (en houdt >= 5 min stand). Tempo per meter breedte (doorsnede) per uur. Samenhang snelheid-hoogte: helling van v/v_gem tegen H/H_gem."""
import numpy as np, os, sys
from scipy.signal import find_peaks
W = os.environ.get("RUNS", "."); M = sys.argv[1] if len(sys.argv) > 1 else "."   # release 1.3: folder with the runs
R = [(n, W) for n in os.environ["REEKS"].split(",")] if os.environ.get("REEKS") else [("SR0", M), ("OP8", W), ("TO2", W), ("TK2", W), ("TK4", W), ("TK6", W)]   # 26 nov.: REEKS (opruimproef)
T0, T1, PROM = 3600, 14400, float(os.environ.get("PROM", "1.0"))
def filt(h, dx):
    n = h.shape[-1]; k = np.fft.rfftfreq(n, dx); F = np.fft.rfft(h - h.mean(-1, keepdims=True), axis=-1)
    F[..., k < 1/300.] = 0; F[..., k > 1/40.] = 0; return np.fft.irfft(F, n, axis=-1)
def xc(a, b): return np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), len(a))
def wrapd(d, Ld): return (d + Ld/2) % Ld - Ld/2
def zaad(f):
    d = np.load(f); t = d["t"]; dx = float(d["dx"]); dz = float(d["dz"])
    if t[-1] < T1 - 1: return None
    k = (t >= T0 - 1) & (t <= T1 + 1); hr = d["h"][k] * dz; h = filt(hr, dx); dt = t[k][1] - t[k][0]; n = h.shape[1]; Ld = n * dx
    j = int(round(120/dt)); sh = []
    for i in range(0, len(h) - j, 4):
        s = np.argmax(xc(h[i], h[i+j])); sh.append(s if s < n//2 else s - n)
    v = np.median(sh) * dx / (j*dt)                         # mm/s
    P = (np.abs(np.fft.rfft(h, axis=1))**2).mean(0); L = 1 / np.fft.rfftfreq(n, dx)[np.argmax(P[1:]) + 1]
    pk = []
    for i in range(len(h)):
        hh = np.concatenate([h[i], h[i]]); p, pr = find_peaks(hh, prominence=PROM); m = (p >= n//2) & (p < n//2 + n)   # periodiek
        p = p[m] % n; pk.append((p * dx, pr["prominences"][m]))
    sporen, open_ = [], []                                   # spoor: lijst (i, x, H)
    for i, (xs, Hs) in enumerate(pk):
        vrij = np.ones(len(xs), bool); nieuw = []
        for sp in open_:
            ii, x0, _ = sp[-1]; verw = (x0 + v*dt) % Ld
            if len(xs) == 0: sporen.append(sp); continue
            dd = np.abs(wrapd(xs - verw, Ld)); dd[~vrij] = np.inf; q = np.argmin(dd)
            if dd[q] < 0.3*L: vrij[q] = False; sp.append((i, xs[q], Hs[q])); nieuw.append(sp)
            else: sporen.append(sp)
        for q in np.where(vrij)[0]: nieuw.append([(i, xs[q], Hs[q])])
        open_ = nieuw
    nt = len(h); sporen += [sp + [("open",)] for sp in open_]
    goed = []
    for sp in sporen:
        af = sp[-1] == ("open",); sp = [s for s in sp if s != ("open",)]
        if (sp[-1][0] - sp[0][0]) * dt >= 120: goed.append((np.array(sp, float), af))
    # snelheid per 10 min
    m10 = int(round(600/dt)); vs, Hs_ = [], []
    for sp, _ in goed:
        x = np.unwrap(sp[:, 1] * 2*np.pi/Ld) * Ld/(2*np.pi)
        for a in range(0, len(sp) - m10, m10):
            vs.append((x[a+m10] - x[a]) / (m10*dt)); Hs_.append(sp[a:a+m10+1, 2].mean())
    vs, Hs_ = np.array(vs), np.array(Hs_)
    # verdwijnen en ontstaan
    eind = [(sp[-1, 0], sp[-1, 1]) for sp, af in goed if not af and (sp[-1, 0] - sp[0, 0]) * dt >= 300]
    begin = [1 for sp, af in goed if sp[0, 0] > 0 and (sp[-1, 0] - sp[0, 0]) * dt >= 300]
    samen = 0
    for ie, xe in eind:
        for sp, _ in goed:
            i0, i1 = sp[0, 0], sp[-1, 0]
            if i0 <= ie and i1 >= ie + 60/dt:
                r = int(ie + 60/dt - i0); xb = sp[min(r, len(sp)-1), 1]
                if abs(wrapd(xb - (xe + v*60), Ld)) < 0.6*L: samen += 1; break
    uur = (T1 - T0) / 3600; per = Ld / 1000 * uur
    ncam = np.mean([len(p[0]) for p in pk]) / (Ld/1000)
    b = np.polyfit(Hs_/Hs_.mean(), vs/vs.mean(), 1)[0] if len(vs) > 5 else np.nan
    return dict(v=v*60, L=L, ncam=ncam, cv=vs.std()/vs.mean(), p10=np.percentile(vs, 10)*60, p90=np.percentile(vs, 90)*60, achter=(vs < 0).mean(),
                weg=len(eind)/per, samen=samen/per, nieuw=len(begin)/per, helling=b, nstuk=len(vs))
print(f"prominentie >= {PROM} mm, 60-240 min; tempo's per m doorsnede per uur; stuk = 10 min van een gevolgde kam")
print("reeks zaden  v gem  kammen/m  CV snelh.  p10-p90 (mm/min)  verdwenen  waarvan samengesmolten  ontstaan  helling v~H  stukken")
for naam, m in R:
    rs = [r for z in (271, 272, 273, 274) if os.path.exists(f := os.path.join(m, f"c23_z{z}_{naam}.npz")) and (r := zaad(f))]
    if not rs: continue
    g = lambda k: np.mean([r[k] for r in rs])
    print(f"{naam:5s} {len(rs):3d}  {g('v'):6.1f}  {g('ncam'):7.1f}  {g('cv'):8.2f}   {g('p10'):6.1f} - {g('p90'):5.1f}     {g('weg'):7.1f}   {g('samen'):7.1f} ({g('samen')/max(g('weg'),1e-9):.0%})    {g('nieuw'):7.1f}   {g('helling'):+6.2f}  {sum(r['nstuk'] for r in rs):6d}")
    print("        per zaad CV " + " ".join(f"{r['cv']:.2f}" for r in rs) + "   verdwenen " + " ".join(f"{r['weg']:.1f}" for r in rs))
