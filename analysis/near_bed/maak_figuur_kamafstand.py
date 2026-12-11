"""Figuur: afwijkingen van de kamafstand lopen met de wind mee langs de ribbelrij (27 nov. 2026; beschrijvend; rekenwijze analyse_harmonica_patroon.py).
Wind van links naar rechts (langs de positieve x-as).
(a) geijkt model _TK2, zaad 271, 60-240 min: venster dat met de gemiddelde migratie meeloopt; kleur = afwijking van de afstand tussen twee gevolgde buurkammen van het gemiddelde
    op dat moment (rood ruim, blauw krap), getekend over het gat tussen die twee kammen, lopend gemiddelde over 2.5 min; zwarte stippen = kammen. Kammen staan ongeveer verticaal; de kleurbanden lopen schuin naar rechts.
(b-d) C(m, tau) = corr(a_j(t), a_{j+m}(t+tau)), gemiddeld over 4 zaden, voor TK2, TO2, SR0; streeplijn m = tau v / L (één ribbel per L/v t.o.v. de kammen).
Uitvoer figuren/figuur_kamafstand.png (TAAL=en: figuur_kamafstand_en.png)."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
FS = float(os.environ.get("LETTERS", "1"))   # 11 dec.: lettervergroting voor de indiening (1 = ongewijzigd)
plt.rcParams["font.size"] *= FS
BR = "\n" if FS > 1 else " "   # bij grotere letters lange titels over twee regels
HIER = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HIER)   # release 1.3
import analyse_harmonica as AH, analyse_harmonica_patroon as P
EN = os.environ.get("TAAL") == "en"; T = lambda nl, en: en if EN else nl
H = os.environ.get("HOOFD", "TK2"); RX = tuple(os.environ.get("REEKS", "TK2,TO2,SR0").split(","))   # 2 dec.: HOOFD=OAL REEKS=OAL,TK2,SR0 voor het korte artikel
SUF = ("" if H == "TK2" else "_" + H.lower()) + ("_espl" if os.environ.get("ESPL") == "1" else "")
NM = dict(TK2=T("geijkt model", "calibrated model"), TO2=T("wandhoogte 2 lagen, vol kruipen", "wall height 2 layers, full creep"), SR0=T("basismodel", "base model"), OAL=T("minimaal model", "minimal model"))
ESPL = os.environ.get("ESPL") == "1"   # 3 dec.: ESPL-draft: TK2 heet daar 'fuller model', geen runcodes
if ESPL: NM["TK2"] = T("vollere model", "fuller model")
if os.environ.get("TERMEN") == "2": NM["TK2"] = T("geijkte model", "calibrated model")   # 11 dec.: termen preprint
RC = "" if ESPL else f" (_{H})"
P.MS = tuple(range(-2, 11)); P.TC = (0, 4, 8, 12, 16, 24, 32, 48, 64)
fig = plt.figure(figsize=(11, 9.2)); NB = max(len(RX), 2); gs = fig.add_gridspec(2, NB, height_ratios=[1.35, 1])
# (a)
S = AH.sporen(AH.pad(H, 271)); Ld, dt, v = S["Ld"], S["dt"], S["v"]; sp = S["sp"]; dxr = 2.0; nb = int(Ld / dxr)
per = {}
for k, r in enumerate(sp):
    for i, x in r.items(): per.setdefault(i, []).append(x % Ld)
i0 = min(per); ii = [i for i in sorted(per) if (AH.T0 + (i - i0) * dt) >= 5400]; img = np.full((len(ii), nb), np.nan); kx, kt = [], []
for row, i in enumerate(ii):
    xs = np.sort(per[i]); sh = v / 60 * (i - i0) * dt
    if len(xs) < 5: continue
    g = (np.roll(xs, -1) - xs) % Ld; a = g / g.mean() - 1
    for j in range(len(xs)):
        b0 = int(((xs[j] - sh) % Ld) / dxr); nbj = int(g[j] / dxr)
        img[row, (b0 + np.arange(nbj)) % nb] = a[j]
    kx += list((xs - sh) % Ld) if True else []; kt += [(AH.T0 + (i - i0) * dt) / 60] * len(xs)
from scipy.ndimage import uniform_filter1d
img = np.where(np.isnan(img), 0, img); img = uniform_filter1d(img, 5, axis=0)   # 2.5 min lopend gemiddelde in de tijd (tegen strepen per opname)
A = fig.add_subplot(gs[0, :])
im = A.imshow(img, aspect="auto", cmap="RdBu_r", vmin=-0.4, vmax=0.4, extent=[0, Ld, (AH.T0 + (ii[-1] - i0) * dt) / 60, (AH.T0 + (ii[0] - i0) * dt) / 60], interpolation="nearest")
A.plot(kx, kt, ".", color="k", ms=0.6)
cb = fig.colorbar(im, ax=A, pad=0.01, fraction=0.03); cb.set_label(T("afstand tot buurkam / gemiddelde − 1", "spacing to neighbour crest / mean − 1"), fontsize=8 * FS)
A.set_xlabel(T("afstand langs de x-as in een venster dat met de gemiddelde migratie meeloopt (mm)", "distance along the x-axis in a window moving with the mean migration (mm)"))
A.set_ylabel(T("tijd (min)", "time (min)"))
A.set_title(T(f"(a) {NM[H]}{RC}, zaad 271: kammen (stippen) in een venster dat meeloopt met {v:.0f} mm/min;{BR}rood = ruime, blauw = krappe afstand",
              f"(a) {NM[H]}{RC}, seed 271: crests (dots) in a window moving at {v:.0f} mm/min;{BR}red = wide, blue = narrow spacing"), fontsize=9 * FS, loc="left")
A.annotate("", xy=(Ld - 20, 96), xytext=(Ld - 90, 96), arrowprops=dict(arrowstyle="->", lw=1.6, color="k"))
A.text(Ld - 95, 96, "wind", ha="right", va="center", fontsize=9 * FS, bbox=dict(fc="white", ec="none", pad=1))
# (b-d)
for q, naam in enumerate(RX):
    Ss = [AH.sporen(AH.pad(naam, z)) for z in AH.ZADEN]; R = [P.maten(s) for s in Ss]
    vv = np.mean([s["v"] for s in Ss]); LL = np.mean([s["L"] for s in Ss])
    M = np.array([[np.nanmean([r[2][(m, tau)] for r in R]) for m in P.MS] for tau in P.TC])
    B = fig.add_subplot(gs[1, q])
    tc = np.array(P.TC, float); ye = np.r_[-2, (tc[1:] + tc[:-1]) / 2, 72]
    B.pcolormesh(np.array(P.MS + (11,)) - 0.5, ye, M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    tt = np.linspace(0, 64, 50); B.plot(tt * vv / LL, tt, "k--", lw=1)
    for y, tau in enumerate(P.TC):
        k = int(np.nanargmax(M[y])); B.plot(P.MS[k], P.TC[y], "o", mfc="none", mec="k", ms=5)
    B.set_yticks([0, 8, 16, 24, 32, 48, 64]); B.set_ylim(72, -2); B.set_xlim(-2.5, 10.5)
    B.set_xlabel(T("m (paren verder met de wind mee)", "m (pairs further downwind)"), fontsize=8 * FS)
    if q == 0: B.set_ylabel(T("tijdverschil τ (min)", "time lag τ (min)"))
    B.set_title(f"({'bcd'[q]}) {NM[naam]}\nv {vv:.0f} mm/min, L {LL:.0f} mm", fontsize=8.5 * FS, loc="left")
fig.text(0.01, 0.005, T(f"(b-{'bcd'[len(RX) - 1]}) C(m, τ): correlatie tussen de afwijking van een afstand nu en die van de afstand m paren verder na τ; rondjes = piek;\nstreep: één ribbel verder per L/v (tijd die een kam over zijn eigen lengte doet). Gemiddeld over 4 zaden.",
                        f"(b-{'bcd'[len(RX) - 1]}) C(m, τ): correlation between the anomaly of a spacing now and that of the spacing m pairs further after τ; circles = peak;\ndashed: one ripple further per L/v (time a crest takes to travel its own length). Mean of 4 seeds."), fontsize=7.5 * FS)
fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(os.path.join(HIER, f"figuur_kamafstand{SUF}_en.png" if EN else f"figuur_kamafstand{SUF}.png"), dpi=130)
print("klaar", "EN" if EN else "NL")
