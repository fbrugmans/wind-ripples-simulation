"""Figuur harmonica-effect en snelheid tegen hoogte (27 nov. 2026; beschrijvend; rekenwijze analyse_harmonica.py). Wind van links naar rechts (langs de positieve x-as).
(a) geijkt model _TK2, zaad 271: gevolgde kammen (sporen >= 30 min) in een venster dat met de gemiddelde migratie meeloopt, kleur = hoogte van de kam (prominentie) t.o.v.
    het gemiddelde van dat moment; een lijn naar rechts = sneller dan gemiddeld.
(b) D(tau) / L tegen tau voor TK2, TO2, SR0: dun per zaad, dik gemiddeld; grijze band = meetruis (D na 1 min van TK2).
(c) snelheid tegen hoogte (stukken van 10 min, beide gedeeld door het gemiddelde van dat tijdvak), TK2, 4 zaden; helling uit de passing en ter vergelijking -1 (gelijke zandstroom over de kam).
Uitvoer figuren/figuur_harmonica.png (TAAL=en: figuur_harmonica_en.png)."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
FS = float(os.environ.get("LETTERS", "1"))   # 11 dec.: lettervergroting voor de indiening (1 = ongewijzigd)
plt.rcParams["font.size"] *= FS
BR = "\n" if FS > 1 else " "   # bij grotere letters lange titels over twee regels
HIER = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HIER)   # release 1.3
import analyse_harmonica as AH
ZADEN = AH.ZADEN; TAUS = np.array(AH.TAUS)
KL = dict(TK2="#7a5a22", TO2="#2b6cb0", SR0="0.45", OAL="#c0392b"); EN = os.environ.get("TAAL") == "en"; T = lambda nl, en: en if EN else nl
H = os.environ.get("HOOFD", "TK2"); RX = tuple(os.environ.get("REEKS", "TK2,TO2,SR0").split(","))   # 2 dec.: HOOFD=OAL REEKS=OAL,TK2,SR0 voor het korte artikel
SUF = ("" if H == "TK2" else "_" + H.lower()) + ("_espl" if os.environ.get("ESPL") == "1" else "")
NM = dict(TK2=T("geijkt model", "calibrated model"), TO2=T("wandhoogte 2 lagen, vol kruipen", "wall height 2 layers, full creep"), SR0=T("basismodel", "base model"), OAL=T("minimaal model", "minimal model"))
ESPL = os.environ.get("ESPL") == "1"   # 3 dec.: ESPL-draft: TK2 heet daar 'fuller model', geen runcodes
if ESPL: NM["TK2"] = T("vollere model", "fuller model")
if os.environ.get("TERMEN") == "2": NM["TK2"] = T("geijkte model", "calibrated model")   # 11 dec.: termen preprint
RC = "" if ESPL else f" (_{H})"
S = {(n, z): AH.sporen(AH.pad(n, z)) for n in RX for z in ZADEN}

def vh(Sx):   # punten (v/vgem, H/Hgem) als snelheid_hoogte
    m = int(round(600 / Sx["dt"])); rows = []
    for r, Hr in zip(Sx["sp"], Sx["HH"]):
        ii = sorted(r)
        for s0 in range(0, len(ii) - m, m):
            a, b = ii[s0], ii[s0 + m]
            if b - a == m: rows.append((a // m, (r[b] - r[a]) / (m * Sx["dt"]) * 60, np.mean([Hr[i] for i in ii[s0:s0 + m + 1]])))
    R = np.array(rows); out = []
    for tv in np.unique(R[:, 0]):
        q = R[:, 0] == tv
        if q.sum() >= 4: out += list(zip(R[q, 1] / R[q, 1].mean(), R[q, 2] / R[q, 2].mean()))
    o = np.array(out); return o[(o[:, 0] > 0) & (o[:, 1] > 0)]

fig = plt.figure(figsize=(11, 8.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
# (a)
A = fig.add_subplot(gs[0, :]); Sa = S[(H, 271)]; dt, Ld, v = Sa["dt"], Sa["Ld"], Sa["v"]
alle = [(i, Sa["HH"][k][i]) for k, r in enumerate(Sa["sp"]) for i in r]
Hm = {}
for i, Hv in alle: Hm.setdefault(i, []).append(Hv)
Hm = {i: np.mean(q) for i, q in Hm.items()}
i0 = min(min(r) for r in Sa["sp"])
for k, r in enumerate(Sa["sp"]):
    ii = np.array(sorted(r)); x = np.array([r[i] for i in ii]); t = (AH.T0 + (ii - i0) * dt) / 60
    xm = x - v / 60 * (ii - i0) * dt                  # meelopend venster
    xm = np.unwrap(xm / Ld * 2 * np.pi) * Ld / (2 * np.pi); xm = xm - Ld * np.floor(xm[0] / Ld)
    hr = np.array([Sa["HH"][k][i] / Hm[i] for i in ii])
    for sh in (-Ld, 0, Ld):
        sc = A.scatter(xm + sh, t, c=hr, cmap="RdYlBu_r", vmin=0.4, vmax=1.6, s=3, lw=0)
A.set_xlim(0, Ld); A.set_ylim(240, 60); A.set_xlabel(T("afstand langs de x-as in een venster dat met de gemiddelde migratie meeloopt (mm)", "distance along the x-axis in a window moving with the mean migration (mm)")); A.set_ylabel(T("tijd (min)", "time (min)"))
A.set_title(T(f"(a) {NM[H]}{RC}, zaad 271: gevolgde kammen, venster loopt mee met {v:.0f} mm/min;{BR}een spoor dat naar rechts afbuigt loopt sneller dan gemiddeld", f"(a) {NM[H]}{RC}, seed 271: tracked crests, window moving at {v:.0f} mm/min;{BR}a track bending to the right moves faster than average"), fontsize=9 * FS, loc="left")
cb = fig.colorbar(sc, ax=A, pad=0.01, fraction=0.03); cb.set_label(T("hoogte kam / gemiddelde", "crest height / mean"), fontsize=8 * FS)
A.annotate("", xy=(Ld - 20, 68), xytext=(Ld - 90, 68), arrowprops=dict(arrowstyle="->", lw=1.6, color="k"))
A.text(Ld - 95, 68, T("wind", "wind"), ha="right", va="center", fontsize=9 * FS, bbox=dict(fc="white", ec="none", pad=1))
# (b)
B = fig.add_subplot(gs[1, 0])
for n in RX[::-1]:
    DD = []
    for z in ZADEN:
        Dr = AH.harmonica(S[(n, z)])[0]; d = np.array([Dr[t] for t in TAUS]) / S[(n, z)]["L"]; DD.append(d)
        B.semilogx(TAUS, d, color=KL[n], lw=0.6, alpha=0.6)
    B.semilogx(TAUS, np.mean(DD, 0), color=KL[n], lw=2.2, marker="o", ms=4, label=NM[n])
d1 = [AH.harmonica(S[(H, z)])[0][1] / S[(H, z)]["L"] for z in ZADEN]
B.axhspan(min(d1), max(d1), color="0.85", zorder=0); B.text(1.05 if H == "TK2" else 9, min(d1) - 0.025, T(f"meetruis ({NM[H]}, na 1 min)", f"measurement noise ({NM[H]}, after 1 min)"), fontsize=7.5 * FS, color="0.35")
B.set_xticks(TAUS); B.set_xticklabels([f"{t:g}" for t in TAUS]); B.set_xlabel(T("tijdverschil τ (min)", "time lag τ (min)")); B.set_ylabel(T("D(τ) / kamafstand", "D(τ) / crest spacing"))
B.set_ylim(0, 0.5); B.legend(fontsize=7.5 * FS, frameon=False, loc="upper left")
B.set_title(T("(b) verandering afstand buurkammen:" + BR + "D(τ) = rms[g(t+τ) − g(t)]\n(dun: per zaad" + ("; bij 64 min weinig paren over in het basismodel)" if "SR0" in RX else ")"), "(b) change in spacing of neighbouring crests:" + BR + "D(τ) = rms[g(t+τ) − g(t)]\n(thin: per seed" + ("; few pairs left at 64 min in the base model)" if "SR0" in RX else ")")), fontsize=9 * FS, loc="left")
# (c)
C = fig.add_subplot(gs[1, 1]); O = np.vstack([vh(S[(H, z)]) for z in ZADEN])
C.loglog(O[:, 1], O[:, 0], ".", color=KL[H], ms=2.5, alpha=0.35)
p = np.polyfit(np.log(O[:, 1]), np.log(O[:, 0]), 1); hx = np.array([0.4, 2])
C.loglog(hx, np.exp(p[1]) * hx ** p[0], color=KL[H], lw=2, label=T(f"passing: $v \\propto H^{{{p[0]:.2f}}}$", f"fit: $v \\propto H^{{{p[0]:.2f}}}$"))
C.loglog(hx, hx ** -1.0, color="0.4", lw=1, ls="--", label=T("$v \\propto H^{-1}$ (gelijke zandstroom over de kam)", "$v \\propto H^{-1}$ (equal sand flux over the crest)"))
C.set_xlim(0.4, 2); C.set_ylim(0.6, 1.7); C.set_xlabel(T("hoogte kam / gemiddelde", "crest height / mean")); C.set_ylabel(T("snelheid / gemiddelde", "speed / mean"))
C.set_xticks([0.4, 0.6, 1, 1.5, 2]); C.set_xticklabels(["0.4", "0.6", "1", "1.5", "2"]); C.set_yticks([0.6, 0.8, 1, 1.25, 1.6]); C.set_yticklabels(["0.6", "0.8", "1", "1.25", "1.6"])
C.minorticks_off(); C.legend(fontsize=7.5 * FS, frameon=False, loc="upper right" if FS == 1 else "lower left")
C.set_title(T(f"(c) {NM[H]}: lagere ribbels sneller \n(stukken van 10 min, 4 zaden, n {len(O)})", f"(c) {NM[H]}: lower ripples faster\n(10-min stretches, 4 seeds, n {len(O)})"), fontsize=9 * FS, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HIER, f"figuur_harmonica{SUF}_en.png" if EN else f"figuur_harmonica{SUF}.png"), dpi=130)
print("figuur: figuren/figuur_harmonica.png; helling TK2 (alle zaden samen)", round(p[0], 2), "meetruis D(1)/L", [round(x, 3) for x in d1])
