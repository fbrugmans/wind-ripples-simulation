"""Figuur 2-5 van de ESPL-draft (opgeruimd/minimaal model _OAL; 3 dec. 2026; beschrijvend). Gegevens uit figuren/reken_figuren_oal.py
(figuren_oal_data.pkl); getallen in de labels van figuur 5 uit startscripts/verplaatsing.txt en zondersalt.txt (gemiddelde van vier zaden, 210-240 min).
Wind van links naar rechts (langs de positieve x-as). Uitvoer (Engels): figuren/figuur_oal_ontstaan_en.png (2), figuur_oal_vorm_en.png (3),
figuur_oal_windpad_en.png (4), figuur_oal_verplaatsing_en.png (5).  Gebruik: python3 figuren/maak_figuren_oal.py [2,3,4,5]"""
import os, sys, pickle, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HIER = os.path.dirname(os.path.abspath(__file__))
D = pickle.load(open(os.path.join(HIER, "figuren_oal_data.pkl"), "rb"))
WIL = sys.argv[1].split(",") if len(sys.argv) > 1 else ["2", "3", "4", "5"]
ZADEN = (271, 272, 273, 274)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.titleweight": "normal", "savefig.dpi": 200, "legend.frameon": False})
INK, GRID, MODEL, FIELD = "#222222", "#d9d9d9", "#c0392b", "#2b6cb0"
ZK = {271: "#0072b2", 272: "#e69f00", 273: "#009e73", 274: "#cc79a7"}   # Okabe-Ito, vaste volgorde per zaad
VE = 5   # verticale overdrijving van de profielen


def wind(ax, x, y, L=60):
    ax.annotate("", xy=(x + L, y), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.text(x - 4, y, "wind", ha="right", va="center", color=INK)


def opslaan(fig, naam):
    p = os.path.join(HIER, naam); fig.savefig(p, bbox_inches="tight", facecolor="white"); plt.close(fig); print("geschreven", p)


# ---------------- Figuur 2: ontstaan en groei ----------------
if "2" in WIL and "fig2" in D:
    R = D["fig2"]; W = R["W"]; tm = np.array([max((a + b) / 2, 0.75) for a, b in W])
    fig = plt.figure(figsize=(10, 7.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.38, wspace=0.32)
    A = fig.add_subplot(gs[0, :]); dx = R["dx"]; n = int(700 / dx); x = np.arange(n) * dx; step = 9.0
    for k, (t, h) in enumerate(zip(R["prof_t"], R["prof"])):
        y = h[:n] - h.mean() - k * step
        A.plot(x, y, color=INK if t < 240 else MODEL, lw=0.8)
        A.text(706, -k * step, "flat bed with noise" if t == 0 else f"{t} min", va="center", fontsize=9)
    A.set_aspect(VE); A.set_xlim(0, 760); A.set_ylim(-(len(R["prof_t"]) - 1) * step - 6, 9)
    A.set_yticks([]); A.spines["left"].set_visible(False); A.set_xlabel("distance along the x-axis (mm)")
    A.set_title(f"(a) minimal model, seed 271: bed profiles (first 700 mm of 2140 mm; vertical exaggeration {VE}x; profiles offset by {step:.0f} mm)")
    wind(A, 600, 5.5)
    pan = [("lam", "(b) dominant wavelength (mm)", None), ("rms", "(c) rms height of the bed (mm)", None), ("sk", "(d) skewness Sk of the mean shape", "nul")]
    for j, (key, tit, nul) in enumerate(pan):
        a = fig.add_subplot(gs[1, j])
        for z in ZADEN:
            a.plot(tm, [R[key][(z, w[0])] for w in W], "o-", ms=3.5, lw=1, color=ZK[z], label=f"seed {z}")
        if nul:
            lo, hi = np.array(R["nul"]).T; a.fill_between(tm, lo, hi, color=GRID, lw=0); a.text(30, -0.12, "noise with the\nsame spectrum", color="0.4", fontsize=8, va="top", ha="center")
            a.axhline(0, color="0.6", lw=0.6)
        a.set_xscale("log"); a.set_xticks([1, 3, 10, 30, 100, 240]); a.set_xticklabels(["1", "3", "10", "30", "100", "240"])
        a.set_xlabel("time since flat bed (min)"); a.set_title(tit); a.grid(axis="y", color=GRID, lw=0.5)
        if key == "lam": a.axhline(107, color=FIELD, ls="--", lw=1); a.text(240, 103, "field 1983: L 107", color=FIELD, fontsize=8.5, va="top", ha="right"); a.set_ylim(0, 180)
        if key == "rms": a.legend(loc="lower right", fontsize=7.8)
    opslaan(fig, "figuur_oal_ontstaan_en.png")

# ---------------- Figuur 3: vorm tegen het veld ----------------
if "3" in WIL:
    R = D["fig3"]; lam = R["lam"]; B = R["B"]
    fig = plt.figure(figsize=(10, 7.4)); gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.42, wspace=0.35)
    A = fig.add_subplot(gs[0, :])
    pb, hb = R["pb"], R["hb"]; i0 = int(np.argmin(hb)); ps = np.roll(pb, -i0) - pb[i0]; ps[ps < 0] += 2 * np.pi
    xm = np.concatenate([ps, [2 * np.pi]]) / (2 * np.pi) * lam; hm = np.concatenate([np.roll(hb, -i0), [hb[i0]]]); hm = hm - hm.min()
    I, S, H = B[:, 2].mean(), B[:, 3].mean(), B[:, 1].mean()
    A.plot([0, I, I + S], [0, H, 0], color=MODEL, lw=1.6, label=f"minimal model, mean of ripples: I {I:.0f}, S {S:.0f}, H {H:.1f} mm (n {len(B)})")
    A.plot([0, 80, 107], [0, 5.1, 0], color=FIELD, lw=1.6, ls="--", label="field 1983, mean: I 80, S 27, H 5.1 mm")
    A.plot(xm, hm, color=MODEL, lw=1, ls=":", label=f"minimal model, mean shape from the harmonic phases (Sk {R['Sk']:+.2f}; amplitude smoothed)")
    A.set_aspect(VE); A.set_xlim(-5, 150); A.set_ylim(-0.5, 8.5); A.set_xlabel("distance from the trough (mm)"); A.set_ylabel("height (mm)")
    A.set_title(f"(a) typical ripple, 210-240 min, four seeds (vertical exaggeration {VE}x; straight lines join trough, crest and trough)")
    A.legend(loc="upper left", fontsize=8.5); wind(A, 118, 7.6, 22); A.grid(color=GRID, lw=0.4)
    veld = dict(L=(107, 21, 58, 170), H=(5.1, 1.5, 1.5, 8.5), S=(27, 8.4, 10, 63), SI=(3.17, 0.75, 1, 6))
    maten = [("L", B[:, 0], "(b) crest spacing L (mm)", (0, 320)), ("H", B[:, 1], "(c) height H (mm)", (0, 16)),
             ("S", B[:, 3], "(d) lee length S (mm)", (0, 140)), ("SI", B[:, 2] / B[:, 3], "(e) symmetry index I/S", (0, 8))]
    for j, (k, v, tit, lim) in enumerate(maten):
        a = fig.add_subplot(gs[1, j]); bins = np.linspace(*lim, 33)
        a.hist(np.clip(v, *lim), bins=bins, color=MODEL, alpha=0.75, edgecolor="white", lw=0.4, density=True)
        m, sd, lo, hi = veld[k]; ymax = a.get_ylim()[1]; top = ymax * 1.3; a.set_ylim(0, ymax * 1.75)
        a.plot([lo, hi], [top, top], color=FIELD, lw=1); a.plot([m - sd, m + sd], [top, top], color=FIELD, lw=4, solid_capstyle="butt")
        a.plot([m], [top], "o", color="white", mec=FIELD, ms=5)
        a.plot([np.mean(v)] * 2, [0, ymax * 1.08], color=MODEL, lw=1, ls="--")
        a.set_title(tit, fontsize=9.3); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlim(*lim)
        a.text(0.98, 0.99, f"model {np.mean(v):.3g} ± {np.std(v):.2g}\nfield {m:g} ± {sd:g}", transform=a.transAxes, ha="right", va="top", fontsize=8)
    fig.text(0.125, 0.0, "(b-e) bars: minimal model per ripple, 210-240 min, four seeds (measuring rule: prominence 3 mm, H ≥ 2.5 mm), dashed: model mean.\n"
             "Blue: field 1983 per ripple (13 sample areas, n 325), mean (circle) ± 1 sd (thick) and range (thin).", fontsize=8.2, color="0.25")
    opslaan(fig, "figuur_oal_vorm_en.png")

# ---------------- Figuur 4: windversnelling per pad ----------------
if "4" in WIL:
    R = D["fig4"]; RX = ["OLPJ", "OPS", "OPG", "OPK", "OLP0"]
    LAB = ["on all\npaths", "not on\njumps", "not on\nsliding", "not on\ncreep\ndistance", "nowhere"]
    if os.environ.get("TERMEN") == "2": LAB[1] = "not on\ntrajec-\ntories"   # 11 dec.: termen preprint
    MT = [("Sk", "(a) slope skewness Sk" if os.environ.get("TERMEN") == "2" else "(a) skewness Sk", 0, None), ("SI", "(b) mean I / mean S" if os.environ.get("TERMEN") == "2" else "(b) symmetry index SI (from means)", 3.0, "field 3.0"),
          ("L", "(c) crest spacing L (mm)", 107, "field 107"), ("v", "(d) migration rate (mm/min)", 0, None)]  # 4 dec.: geen veldlijn; 1983 mat geen migratie van de gemeten ribbels
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.9)); rng = np.random.default_rng(3)
    for a, (k, tit, ref, rl) in zip(ax, MT):
        for i, n in enumerate(RX):
            vals = [(z, R[n][z][k]) for z in ZADEN if z in R[n]]
            for z, v in vals: a.plot(i + (ZADEN.index(z) - 1.5) * 0.09, v, "o", ms=4.5, color=ZK[z], mec="white", mew=0.5, zorder=3)
            mv = np.mean([v for _, v in vals]); a.plot([i - 0.28, i + 0.28], [mv, mv], color=INK, lw=2, solid_capstyle="round", zorder=2)
        if k == "Sk": a.axhline(0.9, color="0.5", ls=":", lw=1); (a.text(-0.45, 0.91, "I/S = 3 train", color="0.4", fontsize=7.5, va="bottom", ha="left") if os.environ.get("TERMEN") == "2" else a.text(4.45, 0.91, "SI-3 train", color="0.4", fontsize=7.5, va="bottom", ha="right"))
        if rl: a.axhline(ref, color=FIELD, ls="--", lw=1); a.text(4.45, ref, rl, color=FIELD, fontsize=8, va="bottom", ha="right")
        a.set_xticks(range(len(RX))); a.set_xticklabels(LAB, fontsize=8); a.set_title(tit, fontsize=9.5); a.grid(axis="y", color=GRID, lw=0.5)
        a.set_xlim(-0.5, 4.5); a.set_ylim(bottom=0)
    hs = [plt.Line2D([], [], marker="o", ls="", color=ZK[z], label=f"seed {z}") for z in ZADEN] + [plt.Line2D([], [], color=INK, lw=2, label="mean")]
    fig.legend(handles=hs, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    fig.suptitle("Wind modulation over the ripple suppressed per transport path, 90-120 min (without modulation anywhere: 3 seeds)" if os.environ.get("TERMEN") == "2" else "Wind acceleration over the ripple switched off per transport path, 90-120 min (without acceleration anywhere: 3 seeds)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97)); opslaan(fig, "figuur_oal_windpad_en.png")

# ---------------- Figuur 5: kruipen en voortglijden ----------------
if "5" in WIL:
    R = D["fig5"]
    RX = [("OAL", "minimal model", "L 140, H 6.1, Sk +1.12"),
          ("VKG", "creep with the sliding rule", "L 287, H 3.8, Sk +0.51"),
          ("VGK", "sliding with the creep rule", "L 199, H 7.8, Sk +1.24"),
          ("VOM", "both rules swapped", "L 255, H 5.4, Sk +0.60"),
          ("ZS4", "no saltation, sliding rule", "no regular pattern (rms 4.8 mm, forms at domain scale)"),
          ("ZS5", "no saltation, creep rule for sliding", "symmetric bumps, wavelength ~26 mm, Sk +0.10")]
    T2 = os.environ.get("TERMEN") == "2"   # 11 dec.: termen preprint; per profiel de regels, getallen als gemiddelde van vier runs
    if T2:
        RX = [("OAL", "minimal model (creep / sliding)", "4-run mean: L 140, H 6.1, Sk +1.12"),
              ("VKG", "sliding / sliding", "4-run mean: L 287, H 3.8, Sk +0.51"),
              ("VGK", "creep / creep", "4-run mean: L 199, H 7.8, Sk +1.24"),
              ("VOM", "sliding / creep", "4-run mean: L 255, H 5.4, Sk +0.60"),
              ("ZS4", "no saltation, sliding displacement rule", "no qualifying pattern in 4 runs (forms at domain scale)"),
              ("ZS5", "no saltation, creep displacement rule", "4-run mean: symmetric bumps, wavelength ~26 mm, Sk +0.10")]
    fig, A = plt.subplots(figsize=(10, 7.6)); Lx = 1000; cur = 0.0; sep = None
    for k, (n, nm, mt) in enumerate(RX):
        h = R[n]["h"]; dx = R[n]["dx"]; m = int(Lx / dx); x = np.arange(m) * dx; rel = h[:m] - h.mean()
        if k == 4: sep = cur - 1.5; cur -= 5
        off = cur - 5.5 - rel.max(); ly = off + rel.max() + 2.2
        A.plot(x, rel + off, color=MODEL if n == "OAL" else INK, lw=0.8)
        A.text(0, ly, f"{nm}", fontsize=9.3, fontweight="bold" if n == "OAL" else "normal")
        A.text(Lx, ly, mt, fontsize=8.5, ha="right", color="0.3")
        if k in (0, 4): A.text(-8, ly, "with saltation" if k == 0 else "without saltation", ha="right", fontsize=8.5, color="0.4", style="italic")
        cur = off + rel.min() - 3.0
    A.axhline(sep, color=GRID, lw=0.8)
    A.set_aspect(VE); A.set_xlim(0, Lx); A.set_ylim(cur, 9)
    A.set_yticks([]); A.spines["left"].set_visible(False); A.set_xlabel("distance along the x-axis (mm)")
    A.plot([990, 990], [2, 7], color=INK, lw=1.5); A.text(985, 4.5, "5 mm", ha="right", va="center", fontsize=8)
    wind(A, 560, 5.5, 60)
    A.set_title(f"Bed profiles after 4 h, one run each (seed 271; first 1000 mm of 2140 mm; vertical exaggeration {VE}x).\nLabels: displacement rule after impact / after wind mobilisation; numbers: mean of four runs, 210-240 min." if T2 else
                f"Bed profiles after 4 h, seed 271 (first 1000 mm of 2140 mm; vertical exaggeration {VE}x). Numbers: mean of four seeds, 210-240 min.", fontsize=9.5)
    opslaan(fig, "figuur_oal_verplaatsing_en.png")
