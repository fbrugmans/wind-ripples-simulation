"""Gemiddeld Fourier-powerspectrum van het bed (19 nov. 2026; beschrijvend; gevraagd door Michiel via Brugmans).

Per opname: P(f) = 2 dx / N |FFT(h - <h>)|^2 (eenzijdig, mm^2 per (1/mm)), f = m / (N dx) in 1/mm; ruw bed (cellen), niet gladgestreken.
Gemiddeld over de opnamen in een tijdvenster en over de zaden. Normering gecontroleerd: som P df = variantie van het bed (Parseval).
(a) artikelmodel _SR0 in de tijd; (b) rijp bed: _SR0 210-240 min, zonder voortglijden _SG0, reeks van 16 uur _SL16 (zaad 271) bij 4, 8 en 16 uur;
(c) f P(f) (variantie per logaritmische band) van het rijpe bed.
Gebruik:  python3 analyse_powerspectrum.py <map met SR0/SG0> <map met SL16>   -> figuren/powerspectrum.png + tekst
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np

MAP = sys.argv[1] if len(sys.argv) > 1 else "."; MAP16 = sys.argv[2] if len(sys.argv) > 2 else HIER
ZADEN = (271, 272, 273, 274)


def psd(map_, reeks, t0, t1, zaden=ZADEN):
    P = []; f = None
    for z in zaden:
        fn = os.path.join(map_, f"c23_z{z}_{reeks}.npz")
        if not os.path.exists(fn): continue
        d = np.load(fn); dx, dz = float(d["dx"]), float(d["dz"]); N = d["h"].shape[1]
        f = np.fft.rfftfreq(N, d=dx)[1:]
        for i in np.where((d["t"] > t0 - 1e-9) & (d["t"] <= t1 + 1e-9))[0]:
            h = d["h"][i] * dz; h = h - h.mean(); F = np.fft.rfft(h)[1:]
            p = 2 * dx / N * np.abs(F) ** 2
            if N % 2 == 0: p[-1] /= 2
            P.append(p)
            if len(P) == 1:   # Parseval-controle
                assert abs(np.sum(p) * (f[1] - f[0]) - h.var()) < 1e-9 * max(h.var(), 1e-12) + 1e-12, "normering"
    return (f, np.mean(P, 0), len(P)) if P else (None, None, 0)


def glad_log(f, p, b=0.04):
    """Glad over een vaste breedte in log f (alleen voor de leesbaarheid; ruw spectrum grijs eronder)."""
    lf = np.log10(f); out = np.empty_like(p)
    for i, x in enumerate(lf): m = np.abs(lf - x) <= b; out[i] = np.exp(np.mean(np.log(p[m])))
    return out


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    tijd = [(30, 30, "0.5 min"), (300, 300, "5 min"), (1800, 1800, "30 min"), (3600, 7200, "1-2 uur"), (12600, 14400, "210-240 min")]
    kl = plt.cm.viridis(np.linspace(0, 0.9, len(tijd)))
    print("Gemiddeld powerspectrum van het bed (ruw, niet gladgestreken); piek = golflengte met de meeste variantie per log-band (f P max). Beschrijvend.")
    for (a, b, lab), c in zip(tijd, kl):
        f, p, n = psd(MAP, "SR0", a, b)
        ax[0].loglog(f, glad_log(f, p), color=c, lw=1.6, label=f"{lab} ({n} opn.)")
        g = glad_log(f, p); j = np.argmax(f * g); print(f"  SR0 {lab:12s} variantie {np.sum(p) * (f[1] - f[0]):.3f} mm2, piek f P bij {1 / f[j]:5.0f} mm")
    rijp = [("SR0", MAP, 12600, 14400, ZADEN, "artikelmodel 210-240 min", "C0"), ("SG0", MAP, 12600, 14400, ZADEN, "zonder voortglijden 210-240 min", "C1"),
            ("SL16", MAP16, 27000, 28800, (271,), "16-uurreeks, 7.5-8 uur (zaad 271)", "C2"), ("SL16", MAP16, 55800, 57600, (271,), "16-uurreeks, 15.5-16 uur (zaad 271)", "C3")]
    for reeks, m, a, b, zz, lab, c in rijp:
        f, p, n = psd(m, reeks, a, b, zz)
        if f is None: print("  ontbreekt:", lab); continue
        g = glad_log(f, p)
        if reeks == "SR0": ax[1].loglog(f, p, color="0.8", lw=0.5, zorder=0)
        ax[1].loglog(f, g, color=c, lw=1.6, label=f"{lab} ({n} opn.)"); ax[2].semilogx(f, f * g, color=c, lw=1.6, label=lab)
        j = np.argmax(f * g); print(f"  {lab:38s} variantie {np.sum(p) * (f[1] - f[0]):.3f} mm2, piek f P bij {1 / f[j]:5.0f} mm")
        if reeks == "SR0":
            k1 = np.argmin(np.abs(1 / f - 1 / f[j] / 2)); print(f"      f P bij de halve piekgolflengte ({1 / f[k1]:.0f} mm): {f[k1] * g[k1] / (f[j] * g[j]):.2f} x de piek")
            # helling van het spectrum aan de korte kant (8-40 mm) en de lange kant (300-1000 mm)
            for lo, hi in ((8, 40), (300, 1000)):
                s = (1 / f >= lo) & (1 / f <= hi); q = np.polyfit(np.log10(f[s]), np.log10(p[s]), 1)[0]; print(f"      helling log P tegen log f bij {lo}-{hi} mm: {q:+.2f}")
    for a_ in ax[:2]:
        a_.set_xlabel("golfgetal f (1/mm)"); a_.set_ylabel("P(f)  (mm² · mm)")
        for lam, t in ((127, "127 mm"), (63.5, "127/2"), (2, "2 mm"), (0.8, "Nyquist 0.8 mm")):
            a_.axvline(1 / lam, color="0.6", lw=0.7, ls=":"); a_.text(1 / lam, 2e-3, t, rotation=90, fontsize=7, color="0.4", va="bottom", ha="right")
        a_.set_ylim(1e-3, 3e3); a_.legend(fontsize=7.5, frameon=False, loc="upper right")
        sec = a_.secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    ax[0].set_title("(a) artikelmodel in de tijd (4 zaden; glad over 0.08 decade)", fontsize=9, loc="left")
    ax[1].set_title("(b) rijp bed (grijs: ongeglad spectrum artikelmodel)", fontsize=9, loc="left")
    ax[2].set_xlabel("golfgetal f (1/mm)"); ax[2].set_ylabel("f · P(f)  (mm²)"); ax[2].set_title("(c) variantie per log-band, rijp bed", fontsize=9, loc="left")
    ax[2].set_xlim(1e-3, 0.5); ax[2].axvline(1 / 127, color="0.6", lw=0.7, ls=":"); ax[2].axvline(2 / 127, color="0.6", lw=0.7, ls=":"); ax[2].legend(fontsize=7.5, frameon=False)
    sec = ax[2].secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    fig.tight_layout(); fig.savefig(os.path.join(HIER, "figuren", "powerspectrum.png"), dpi=150); print("figuur: figuren/powerspectrum.png")

    # 19 nov. (verzoek Brugmans en Michiel): (d) f P in log-log; (e) P in log-lin, f lineair tot 9 x de grondgolf, harmonischen aangegeven
    fig2, bx = plt.subplots(1, 2, figsize=(15, 5.4))
    f0 = None
    for reeks, m, a, b, zz, lab, c in rijp:
        f, p, n = psd(m, reeks, a, b, zz)
        if f is None: continue
        g = glad_log(f, p)
        bx[0].loglog(f, f * g, color=c, lw=1.6, label=lab)
        if reeks == "SR0":
            bx[0].loglog(f, f * p, color="0.8", lw=0.5, zorder=0); f0 = f[np.argmax(f * g)]
            bx[1].semilogy(f, p, color="0.75", lw=0.6, zorder=0, label="artikelmodel, ongeglad")
        k = 3; gl = np.convolve(p, np.ones(k) / k, "same"); bx[1].semilogy(f, gl, color=c, lw=1.4, label=f"{lab} (glad over {k} modes)")
    for (a, b, lab), c in zip(tijd[:3], kl[:3]):
        f, p, n = psd(MAP, "SR0", a, b); bx[0].loglog(f, f * glad_log(f, p), color=c, lw=1.0, ls="--", label=f"artikelmodel {lab}")
    bx[0].set_xlabel("golfgetal f (1/mm)"); bx[0].set_ylabel("f · P(f)  (mm²)"); bx[0].set_ylim(1e-3, 10); bx[0].legend(fontsize=7.5, frameon=False, loc="upper right")
    bx[0].set_title("(d) f · P(f), log-log (grijs: ongeglad artikelmodel 210-240 min)", fontsize=9, loc="left")
    sec = bx[0].secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    for j in range(1, 10):
        bx[1].axvline(j * f0, color="0.55", lw=0.7, ls=":"); bx[1].text(j * f0, 2e3, f"{j}" if j > 1 else f"grondgolf\n{1 / f0:.0f} mm", fontsize=7.5, color="0.35", ha="center", va="top")
    bx[1].set_xlim(0, 9.5 * f0); bx[1].set_ylim(1e-1, 3e3); bx[1].set_xlabel("golfgetal f (1/mm), lineair"); bx[1].set_ylabel("P(f)  (mm² · mm)")
    bx[1].set_title("(e) P(f), log-lin; stippellijnen: grondgolf en harmonischen 2-9 (f = j / 126 mm)", fontsize=9, loc="left"); bx[1].legend(fontsize=7.5, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.88))
    sec = bx[1].secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    sec.set_ticks([126, 63, 42, 31.5, 25, 21, 18, 16, 14])
    fig2.tight_layout(); fig2.savefig(os.path.join(HIER, "figuren", "powerspectrum2.png"), dpi=150); print("figuur: figuren/powerspectrum2.png")

    # 19 nov. (verzoek Brugmans): (f) P log-lin van alleen 5 minuten; grondgolf = piek van f P op 5 min
    fig3, cx = plt.subplots(figsize=(9, 5.4))
    f, p5, n5 = psd(MAP, "SR0", 300, 300); g5 = glad_log(f, p5); f05 = f[np.argmax(f * g5)]
    fb, pb, nb = psd(MAP, "SR0", 240, 360)
    cx.semilogy(f, p5, color="0.75", lw=0.7, label=f"5 min, ongeglad ({n5} opn.: 4 zaden)")
    cx.semilogy(f, np.convolve(p5, np.ones(3) / 3, "same"), color="C0", lw=1.5, label="5 min, glad over 3 modes")
    cx.semilogy(fb, np.convolve(pb, np.ones(3) / 3, "same"), color="C1", lw=1.2, ls="--", label=f"4-6 min ({nb} opn.), glad over 3 modes")
    for j in range(1, 10):
        cx.axvline(j * f05, color="0.55", lw=0.7, ls=":"); cx.text(j * f05, 4e2, f"{j}" if j > 1 else f"grondgolf\n{1 / f05:.0f} mm", fontsize=7.5, color="0.35", ha="center", va="top")
    cx.set_xlim(0, 9.5 * f05); cx.set_ylim(1e-1, 5e2); cx.set_xlabel("golfgetal f (1/mm), lineair"); cx.set_ylabel("P(f)  (mm² · mm)")
    cx.set_title(f"(f) artikelmodel na 5 minuten, P(f) log-lin; stippellijnen: grondgolf ({1 / f05:.0f} mm, piek van f P) en harmonischen 2-9", fontsize=9, loc="left")
    cx.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.86))
    sec = cx.secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    sec.set_ticks([round(1 / (j * f05), 1) for j in range(1, 10)])
    fig3.tight_layout(); fig3.savefig(os.path.join(HIER, "figuren", "powerspectrum_5min.png"), dpi=150); print(f"figuur: figuren/powerspectrum_5min.png (grondgolf 5 min {1 / f05:.0f} mm)")

    # 19 nov. (vraag Brugmans): dezelfde figuur met de grondgolf op het maximum van P zelf (ongeglad, f < 0.03 per mm), niet op de piek van f P
    fig4, dx_ = plt.subplots(figsize=(9, 5.4)); s = f < 0.03; f0P = f[s][np.argmax(p5[s])]
    dx_.semilogy(f, p5, color="0.75", lw=0.7, label=f"5 min, ongeglad ({n5} opn.: 4 zaden)")
    dx_.semilogy(f, np.convolve(p5, np.ones(3) / 3, "same"), color="C0", lw=1.5, label="5 min, glad over 3 modes")
    dx_.semilogy(fb, np.convolve(pb, np.ones(3) / 3, "same"), color="C1", lw=1.2, ls="--", label=f"4-6 min ({nb} opn.), glad over 3 modes")
    for j in range(1, 10):
        dx_.axvline(j * f0P, color="0.55", lw=0.7, ls=":"); dx_.text(j * f0P, 4e2, f"{j}" if j > 1 else f"grondgolf\n{1 / f0P:.0f} mm", fontsize=7.5, color="0.35", ha="center", va="top")
    dx_.axvline(1 / 133.75, color="C3", lw=0.8, ls="--"); dx_.text(1 / 133.75, 1.5e-1, "134 mm", color="C3", fontsize=7.5, rotation=90, ha="right", va="bottom")
    dx_.set_xlim(0, 9.5 * f0P); dx_.set_ylim(1e-1, 5e2); dx_.set_xlabel("golfgetal f (1/mm), lineair"); dx_.set_ylabel("P(f)  (mm² · mm)")
    dx_.set_title(f"(g) artikelmodel na 5 minuten, P(f) log-lin; grondgolf = maximum van P ({1 / f0P:.0f} mm) en harmonischen 2-9", fontsize=9, loc="left")
    dx_.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.86))
    sec = dx_.secondary_xaxis("top", functions=(lambda x: 1 / np.maximum(x, 1e-9), lambda x: 1 / np.maximum(x, 1e-9))); sec.set_xlabel("golflengte (mm)")
    sec.set_ticks([round(1 / (j * f0P), 1) for j in range(1, 10)])
    fig4.tight_layout(); fig4.savefig(os.path.join(HIER, "figuren", "powerspectrum_5min_Pmax.png"), dpi=150); print(f"figuur: figuren/powerspectrum_5min_Pmax.png (maximum van P {1 / f0P:.0f} mm)")
