"""13 dec. 2026 (vraag Brugmans: de drie belangrijkste figuren over de hoogtegrens in de preprint): figuren 8, 9 en 10 van de preprint in het formaat
van figuren 1-7 (breedte ~11 inch, letters ~11 pt, Engels). Zelfde gegevens als de werkfiguren (LEESMIJ 13 dec.):
  8  hoogtebalans per proces (startscripts/hoogtebalans.npz; als figuren/maak_figuur_hoogtebalans.py)
  9  wind en inslagen op de gemiddelde ribbel tijdens de groei (startscripts/mechanisme_{g02,g05,g10,g20,verzadigd}.npz; als figuren/maak_figuur_groeimomenten.py)
 10  waarom de kam hoogte verliest (startscripts/mechanisme_verzadigd.npz, startscripts/kambaan.txt; als figuren/maak_figuur_kamverlies.py)
Schrijft indiening_aeolian_research/figuren_pdf/figure<n>.pdf en figure<n>.png (200 dpi). Gebruik: python3 indiening_aeolian_research/figuren_hoogtegrens.py [8,9,10]"""
import os, re, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
ST = os.environ.get("OUT", "."); UIT = os.path.dirname(os.path.abspath(__file__))   # release 1.3.2: intermediate files in OUT, figures next to the script
WIL = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [8, 9, 10]
def bewaar(fig, n):
    os.makedirs(UIT, exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(UIT, f"figure{n}.{ext}"), dpi=200, bbox_inches="tight")
    print("geschreven figure", n)

# ---------------- figuur 8: hoogtebalans ----------------
if 8 in WIL:
    D = np.load(os.path.join(ST, "hoogtebalans.npz")); ZADEN = (271, 272, 273, 274)
    VENSTERS = [(0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120)]
    REEKS = [("MGV", "level start", "#2b6cb5"), ("MG143", "sinusoid 6 mm", "#e08a1e"), ("MGH", "sinusoid 12 mm", "#9b1d20")]
    def vensters(r):
        V = [D[f"{r}_{z}"] for z in ZADEN]; uit = []
        for a, b in (VENSTERS[1:] if r == "MGH" else VENSTERS):
            rows = [v[(v[:, 0] > a) & (v[:, 0] <= b)] for v in V]; rows = [x for x in rows if len(x)]
            if rows: uit.append(np.concatenate(rows).mean(0))
        A = np.array(uit); return A[:, 1], np.column_stack([A[:, 2:], A[:, 5] + A[:, 6], A[:, 2:].sum(1)])
    PAN = [(0, "(a) impact creep", (-2, 26)), (1, "(b) wind-driven sliding", (-4, 14)), (2, "(c) avalanching", (-12, 1)),
           (5, "(d) landing + ejection", (-36, 26)), (6, "(e) total", (-22, 52))]
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.0)); axs = axs.ravel(); EIND = 1.52; data = {r: vensters(r) for r, _, _ in REEKS}
    for n, (j, tit, yl) in enumerate(PAN):
        ax = axs[n]; ax.axhline(0, color="0.6", lw=0.8); ax.axvline(EIND, color="0.4", lw=1, ls="--")
        for r, lab, kl in REEKS:
            x, Y = data[r]; y = Y[:, j]
            ax.plot(x, np.clip(y, *yl), "-", color=kl, lw=1.6, marker="o", ms=3.5, label=lab, zorder=3)
            ax.plot(x[0], np.clip(y[0], *yl), marker="s", ms=6.5, mfc="white", mec=kl, mew=1.5, zorder=4)
            for xi, yi in zip(x, y):
                if yi > yl[1] or yi < yl[0]:
                    ax.plot(xi, np.clip(yi, *yl), marker="^" if yi > yl[1] else "v", ms=8, color=kl, zorder=5)
                    ax.annotate(f"{yi:+.0f}", (xi, np.clip(yi, *yl)), xytext=(-24, -12 if yi > yl[1] else 4), textcoords="offset points", fontsize=9, color=kl)
        ax.set_ylim(*yl); ax.set_xlim(0, 1.95); ax.set_title(tit, fontsize=11, loc="left")
        if n % 3 == 0: ax.set_ylabel("σ (h⁻¹)")
        if n >= 3: ax.set_xlabel("bed rms, 100–200 mm band (mm)")
        sec = ax.secondary_xaxis("top", functions=(lambda r: 2 * np.sqrt(2) * r, lambda h: h / (2 * np.sqrt(2)))); sec.set_xticks([0, 1, 2, 3, 4, 5]); sec.tick_params(labelsize=9)
        if n < 3: sec.set_xlabel("crest–trough height of a sinusoid (mm)", fontsize=9.5)
    axs[0].text(EIND - 0.04, 25, "final state", fontsize=9, color="0.3", ha="right", va="top")
    axs[4].legend(fontsize=9, loc="upper right", title="open square = start", title_fontsize=8.5, frameon=False)
    ax = axs[5]; sec.set_xlabel("")
    def gem(r, a, b):
        V = [D[f"{r}_{z}"] for z in ZADEN]; X = np.concatenate([v[(v[:, 0] > a) & (v[:, 0] <= b)] for v in V]); return X[:, 2:].mean(0)
    TOEST = [("growing\n5–10 min", [gem("MGV", 5, 10)]), ("final state\n60–120 min", [gem(r, 60, 120) for r, _, _ in REEKS]), ("above final\nsinusoid 6 mm\n0.5–2 min", [gem("MG143", 0.5, 2)])]
    KL = ["#4c9a2a", "#8fbf4a", "#8a6d3b", "#5b8fd1", "#c0504d"]; NAMEN = ["creep", "sliding", "avalanching", "landing", "ejection"]; bw = 0.15
    for s, (lab, L) in enumerate(TOEST):
        v = np.mean(L, axis=0)
        for p in range(5): ax.bar(s + (p - 2) * bw, v[p], bw, color=KL[p], label=NAMEN[p] if s == 0 else None)
        ax.plot([s - 2.6 * bw, s + 2.6 * bw], [v.sum()] * 2, color="k", lw=2.2, label="total" if s == 0 else None)
    ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([t[0] for t in TOEST], fontsize=9.5); ax.set_ylim(-100, 75)
    ax.set_title("(f) balance in three states", fontsize=11, loc="left"); ax.set_ylabel("σ (h⁻¹)"); ax.legend(fontsize=8.5, ncol=2, loc="lower left", frameon=False)
    fig.suptitle("Contribution of each process to the growth of relief in the main band (minimal model, 4 seeds)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); bewaar(fig, 8); plt.close(fig)

# ---------------- figuur 9: groeimomenten ----------------
if 9 in WIL:
    MOM = [("g02", "2–3 min"), ("g05", "4–6 min"), ("g10", "9–11 min"), ("g20", "19–21 min"), ("verzadigd", "60–70 min")]
    KLR = ["#c6dbef", "#6baed6", "#2171b5", "#08306b", "#000000"]
    fig, axs = plt.subplots(5, 1, figsize=(10, 11.5), sharex=True)
    for (m, lab), kl in zip(MOM, KLR):
        d = np.load(os.path.join(ST, f"mechanisme_{m}.npz")); xc, zc = d["xc"], d["zc"]; Ib, Sb = float(d["Ib"]), float(d["Sb"]); nb = len(xc) // 2
        X = np.concatenate([[-Ib], xc, [Sb]]); Z = np.concatenate([[0], zc, [0]]); rate = d["rate"]; tot = rate.sum(1); ejr = (rate * d["ej"]).sum(1); IB = d["IB"]
        w = np.concatenate([np.full(nb, Ib / nb), np.full(nb, Sb / nb)]); g = (tot * w).sum() / w.sum(); lw = 2.4 if m == "verzadigd" else 1.6
        axs[0].plot(X, Z, color=kl, lw=lw, label=f"{lab}: L {Ib + Sb:.0f} mm, H {float(d['Hb']):.1f} mm, I/S {Ib / Sb:.2f}")
        axs[1].plot(d["xr"], d["f"], color=kl, lw=lw); axs[2].step(xc, tot / g, where="mid", color=kl, lw=lw)
        axs[3].step(xc, ejr, where="mid", color=kl, lw=lw); axs[4].plot(xc, IB[:, :, 5].sum(1) / np.maximum(IB[:, :, 0].sum(1), 1), color=kl, lw=lw)
    TIT = ["(a) mean profile, height above the downwind trough (vertically exaggerated)", "(b) wind factor, mean over the actual beds",
           "(c) impacts per unit length, relative to the mean over the ripple", "(d) ejected grains (mm⁻¹ min⁻¹)", "(e) grains ejected per impact"]
    YL = ["height (mm)", "wind factor", "relative", "mm⁻¹ min⁻¹", "per impact"]
    for ax, t, yl in zip(axs, TIT, YL): ax.set_title(t, fontsize=11, loc="left"); ax.set_ylabel(yl); ax.axvline(0, color="0.6", lw=0.7, ls=":")
    axs[1].axhline(1, color="0.6", lw=0.8); axs[2].axhline(1, color="0.6", lw=0.8); axs[0].legend(fontsize=9, loc="upper left", frameon=False)
    axs[0].annotate("", xy=(55, 5.6), xytext=(30, 5.6), arrowprops=dict(arrowstyle="->", lw=1.4)); axs[0].text(32, 5.75, "wind", fontsize=10); axs[0].set_ylim(-0.3, 6.4)
    axs[-1].set_xlabel("distance from the crest (mm)")
    fig.suptitle("Wind and impacts on the mean ripple during growth from a level bed (minimal model, 4 seeds)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98)); bewaar(fig, 9); plt.close(fig)

# ---------------- figuur 10: kamverlies ----------------
if 10 in WIL:
    _FA = (1.0702, 0.093069, 0.10838, 0.024835, 0.041603, 0.0010625); _FB = (0.036989, 0.15765, 0.11518, 0.0020249, 0.0028725, 0.00053483)
    def ab_fit(e):
        R = np.log(2 * np.pi / e); a, b = _FA, _FB
        return 2 + (a[0] + a[1]*R + a[2]*R**2 + a[3]*R**3) / (1 + a[4]*R**2 + a[5]*R**4), (b[0] + b[1]*R + b[2]*R**2 + b[3]*R**3) / (1 + b[4]*R**2 + b[5]*R**4)
    dx = 0.4e-3; L = 143e-3; N = int(round(4 * L / dx)); x = np.arange(N) * dx
    k = 2 * np.pi * np.fft.rfftfreq(N, d=dx); kk = np.abs(k); Af, Bf = ab_fit(np.where(kk > 0, kk * 1e-4, 1.0))
    kern = np.where(kk > 0, Af * kk + 1j * Bf * k, 0); filt = np.exp(-0.5 * (k * 2e-3) ** 2)
    def factor(h): dd = np.fft.irfft(kern * filt * np.fft.rfft(h - h.mean()), n=N); return np.sqrt(np.maximum(1 + dd, 0))
    fig = plt.figure(figsize=(11, 8.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05]); a0 = fig.add_subplot(gs[0, :]); a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1])
    m = (x >= L) & (x < 2.5 * L); xs = (x[m] - 1.5 * L) * 1e3
    for H, kl, ls in ((3, "#9ecae1", "-"), (6, "#4a86c5", "-"), (12, "#9e9e9e", ":")):
        h = 0.5 * H * 1e-3 * np.cos(2 * np.pi * (x - 1.5 * L) / L); a0.plot(xs, factor(h)[m], color=kl, lw=1.6, ls=ls, label=f"sinusoid, crest–trough {H} mm")
    d = np.load(os.path.join(ST, "mechanisme_verzadigd.npz")); xr, fr = d["xr"], d["f"]
    a0.plot(xr, fr, color="k", lw=2.4, label=f"mean model ripple (H {float(d['Hb']):.1f} mm, 60–70 min)"); im = np.argmax(fr); a0.plot(xr[im], fr[im], "o", color="k", ms=5)
    a0.axhline(1, color="0.6", lw=0.8); a0.axvline(0, color="0.6", lw=0.8, ls="--"); a0.set_xlim(-71.5, 71.5); a0.set_ylim(-0.05, 1.75)
    a0.annotate("", xy=(68, 1.62), xytext=(45, 1.62), arrowprops=dict(arrowstyle="->", lw=1.4)); a0.text(47, 1.66, "wind", fontsize=10)
    a0.set_xlabel("distance from the crest (mm)"); a0.set_ylabel("wind factor"); a0.set_title("(a) wind factor over sinusoids and over the mean model ripple", fontsize=11, loc="left")
    a0.legend(fontsize=9, loc="lower left", frameon=False)
    Uk, zk = d["Uk"], d["zk"]; z = np.linspace(0.3, 30, 300); U = np.interp(np.log(z * 1e-3), np.log(zk), Uk); u0 = 0.35 / 0.4 * np.log(z * 1e-3 / (0.2e-3 / 30))
    fk, fdo, flij = fr[np.argmin(abs(xr))], fr[0], fr.min()
    a1.plot(U * fk, z, color="k", lw=2.2, label=f"crest (× {fk:.2f})"); a1.plot(U * fdo, z, color="#4a86c5", lw=1.6, ls="--", label=f"upwind trough (× {fdo:.2f})")
    a1.plot(U * flij, z, color="#4a86c5", lw=1.2, ls=":", label=f"lee, minimum (× {flij:.2f})"); a1.plot(U, z, color="0.45", lw=1.2, label="level bed")
    a1.plot(u0, z, color="0.7", lw=1, ls="-.", label="level bed, no grains"); a1.set_ylim(0, 30); a1.set_xlim(0, 8)
    a1.set_xlabel("wind speed (m s⁻¹)"); a1.set_ylabel("height above local bed (mm)"); a1.set_title("(b) wind profile with grain feedback", fontsize=11, loc="left"); a1.legend(fontsize=8.5, loc="upper left", frameon=False)
    tekst = open(os.path.join(ST, "kambaan.txt")).read()
    def lees(sectie):
        s = tekst.split(sectie, 1)[1].split("===", 1)[0]; uit = []
        for kop, blok in re.findall(r"\n    (H < 5|H 5-7|H >= 7) \((.*?)(?=\n    (?:H |alle)|\Z)", s, flags=re.S):
            n, hg = re.search(r"(\d+) ribbel-opnamen, H gem\. ([\d.]+)", blok).groups()
            ik, idl = map(float, re.search(r"inslagen per mm per min\s+kam\s+([\d.]+)\s+dal\s+([\d.]+)", blok).groups())
            ek, edl = map(float, re.search(r"ejecties uitgevoerd\s+kam\s+([\d.]+)\s+dal\s+([\d.]+)", blok).groups())
            uit.append((float(hg), int(n), ik / idl, ek / edl, ik * ek / (idl * edl)))
        return np.array(uit)
    A, Zr = lees("=== _IB:"), lees("=== _IBZ:")
    a2.axhline(1, color="0.6", lw=0.8)
    a2.plot(A[:, 0], A[:, 2], "o-", color="#b5462b", lw=2, ms=6.5, label="impacts per unit length")
    a2.plot(A[:, 0], A[:, 3], "s-", color="#2b6cb5", lw=2, ms=6, label="ejected per impact")
    a2.plot(A[:, 0], A[:, 4], "^--", color="k", lw=1.2, ms=6, label="ejected per unit length")
    a2.plot(Zr[:, 0], Zr[:, 2], "o:", color="#b5462b", mfc="white", lw=1.2, ms=6, label="impacts, no modulation\non trajectories")
    a2.set_xlim(3.5, 11); a2.set_ylim(0.85, 2.65); a2.set_xlabel("ripple height H (mm)"); a2.set_ylabel("crest / trough")
    a2.set_title("(c) crest relative to trough, per height class", fontsize=11, loc="left"); a2.legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=False)
    fig.suptitle("Why the crest loses height (minimal model, 4 seeds)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); bewaar(fig, 10); plt.close(fig)
