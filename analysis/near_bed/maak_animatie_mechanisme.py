"""13 dec. 2026 (suggestie Brugmans: figuur_mechanisme leent zich voor een animatie). Beschrijvend; zelfde gegevens en regels als figuur_mechanisme en figuur_groeimomenten.
Beelden: vensters van 1 min, stap 30 s, 0.5-21 min uit _GR (startscripts/mechanisme_anim/tNNNN.npz, middentijd NNNN s; startscripts/mechanisme_anim/reken.sh),
plus de verzadigde ribbel 60-70 min (startscripts/mechanisme_verzadigd.npz, _IB/_WP). Ribbeldrempels meegeschaald met het reliëf (r), zoals figuur_groeimomenten.
Per beeld: (a) wind boven het gemiddelde profiel, verticaal 3 x overdreven (pijlen in hetzelfde stelsel, dus ook steiler; lengte 5 mm per m/s) met de neerdalende korrels uit sprongen vanaf 5 mm (die slaan vrijwel alles weg),
(b) windfactor, (c) inslagen per mm per min per sprongklasse, (d) weggeslagen per mm per min en per inslag; rechts H en I/S tegen de tijd.
Grijs gestreept in (b)-(d): de verzadigde ribbel. Gebruik: python3 figuren/maak_animatie_mechanisme.py   (TAAL=en: Engelse versie)
Uitvoer figuren/animatie_mechanisme(_en).gif en .mp4 (H.264, 20 beelden/s, 135 dpi; via figuren/png_naar_mp4.swift, AVFoundation van macOS)."""
import os, glob, io, tempfile, shutil, subprocess, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
HIER = os.path.dirname(os.path.abspath(__file__)); ST = os.environ.get("OUT", ".")   # release 1.3.2: intermediate files in OUT
EN = os.environ.get("TAAL", "nl") == "en"
def T(nl, en): return en if EN else nl
KLAS = ["< 1 mm", "1–5 mm", "5–20 mm", "≥ 20 mm"]; KKL = ["#9e9e9e", "#5b8fd1", "#e08a1e", "#9b1d20"]
F = sorted(glob.glob(os.path.join(ST, "mechanisme_anim", "t*.npz")))
B = [(int(os.path.basename(p)[1:5]) / 60, dict(np.load(p))) for p in F] + [(65.0, dict(np.load(os.path.join(ST, "mechanisme_verzadigd.npz"))))]
ust, kap, z0 = 0.35, 0.4, 0.2e-3 / 30
def U(d, zr_mm):
    zr = np.asarray(zr_mm) * 1e-3; return np.where(zr <= z0, 0.0, np.interp(np.log(np.maximum(zr, z0)), np.log(d["zk"]), d["Uk"]))
V = B[-1][1]; XL = (-100, 62); ZT = 14
tijd = np.array([t for t, _ in B[:-1]]); Hs = np.array([float(d["Hb"]) for _, d in B[:-1]]); IS = np.array([float(d["Ib"]) / float(d["Sb"]) for _, d in B[:-1]])
def profiel(d): xc, zc = d["xc"], d["zc"]; return np.concatenate([[-float(d["Ib"])], xc, [float(d["Sb"])]]), np.concatenate([[0], zc, [0]])
MAP = tempfile.mkdtemp(prefix="anim_mech_"); beelden = []
for k, (t, d) in enumerate(B):
    fig = plt.figure(figsize=(13, 8.2), dpi=90); gs = fig.add_gridspec(4, 2, width_ratios=[3.2, 1], height_ratios=[1.6, 0.8, 0.9, 0.9], hspace=0.45, wspace=0.32)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[1, 0], sharex=a); c = fig.add_subplot(gs[2, 0], sharex=a); e = fig.add_subplot(gs[3, 0], sharex=a)
    h1 = fig.add_subplot(gs[0:2, 1]); h2 = fig.add_subplot(gs[2:4, 1])
    X, Z = profiel(d); xr, f = d["xr"], d["f"]; hr = np.interp(xr, X, Z)
    # (a) wind op ware schaal + neerdalende korrels
    zrel = np.linspace(0, ZT, 120); XX, ZR = np.meshgrid(xr, zrel); uu = U(d, ZR) * f[None, :]
    a.pcolormesh(XX, ZR + hr[None, :], uu, cmap="Blues", shading="auto", vmin=0, vmax=5.5)
    cs = a.contour(XX, ZR + hr[None, :], uu, levels=[1, 2, 3, 4], colors="#1f3d66", linewidths=0.6); a.clabel(cs, fmt="%d m/s", fontsize=7)
    a.fill_between(X, -2, Z, color="#e8d9b5", zorder=3); a.plot(X, Z, color="#7a6232", lw=1.3, zorder=4)
    xc, zc, rate, vv, al = d["xc"], d["zc"], d["rate"], d["vv"], d["al"]
    for cl in (2, 3):
        for j in range(2 * (cl - 2), len(xc), 4):
            if d["IB"][j, cl, 0] < 30: continue
            L_ = vv[j, cl] * 5.0; a.quiver(xc[j], zc[j], L_ * np.cos(al[j, cl]), -L_ * np.sin(al[j, cl]), angles="xy", scale_units="xy", scale=1, pivot="tip",
                                          color=KKL[cl], width=0.0016 + 0.004 * rate[j, cl] / 90, headwidth=3.2, headlength=4, headaxislength=3.6, zorder=5)
    a.set_xlim(*XL); a.set_ylim(-1, ZT); a.set_aspect(3); a.set_ylabel(T("hoogte (mm)", "height (mm)"))
    a.annotate("", xy=(XL[1] - 2, ZT - 3), xytext=(XL[1] - 18, ZT - 3), arrowprops=dict(arrowstyle="->", lw=1.4)); a.text(XL[1] - 17, ZT - 2.4, T("wind", "wind"), fontsize=9)
    a.set_title(T("(a) wind (m/s) boven het gemiddelde profiel, verticaal 3 x overdreven (pijlen ook); inslag uit sprongen 5–20 mm (oranje), ≥ 20 mm (rood)",
                  "(a) wind (m/s) over the mean profile, vertical exaggeration × 3 (arrows too); impacts from hops 5–20 mm (orange), ≥ 20 mm (red)"), fontsize=9, loc="left")
    # (b) windfactor
    b.plot(V["xr"], V["f"], color="0.55", lw=1.1, ls="--"); b.plot(xr, f, color="#1f3d66", lw=2); b.axhline(1, color="0.7", lw=0.7)
    b.set_ylim(0.3, 1.6); b.set_ylabel(T("windfactor", "wind factor")); b.set_title(T("(b) windfactor (grijs: verzadigd, 60–70 min)", "(b) wind factor (grey: mature, 60–70 min)"), fontsize=9, loc="left")
    # (c) inslagen gestapeld
    bot = np.zeros(len(xc))
    for cl in range(4): c.fill_between(xc, bot, bot + rate[:, cl], color=KKL[cl], alpha=0.85, step="mid", label=T(f"sprongen {KLAS[cl]}", f"hops {KLAS[cl]}")); bot = bot + rate[:, cl]
    c.step(V["xc"], V["rate"].sum(1), where="mid", color="0.35", lw=1, ls="--"); c.set_ylim(0, 480); c.set_ylabel(T("per mm per min", "per mm per min"))
    c.legend(fontsize=7.5, ncol=4, loc="upper left", frameon=False); c.set_title(T("(c) inslagen", "(c) impacts"), fontsize=9, loc="left")
    # (d) weggeslagen
    bot = np.zeros(len(xc))
    for cl in range(4): ee = rate[:, cl] * d["ej"][:, cl]; e.fill_between(xc, bot, bot + ee, color=KKL[cl], alpha=0.85, step="mid"); bot = bot + ee
    e.step(V["xc"], (V["rate"] * V["ej"]).sum(1), where="mid", color="0.35", lw=1, ls="--"); e.set_ylim(0, 360); e.set_ylabel(T("per mm per min", "per mm per min"))
    e2 = e.twinx(); e2.plot(xc, d["IB"][:, :, 5].sum(1) / np.maximum(d["IB"][:, :, 0].sum(1), 1), color="k", lw=1.4); e2.set_ylim(0.3, 0.9); e2.set_ylabel(T("per inslag", "per impact"))
    e.set_title(T("(d) weggeslagen korrels (vlakken) en weggeslagen per inslag (zwarte lijn)", "(d) ejected grains (areas) and ejected per impact (black line)"), fontsize=9, loc="left")
    e.set_xlabel(T("afstand tot de kam (mm)", "distance from the crest (mm)"))
    for ax in (a, b, c, e): ax.axvline(0, color="0.6", lw=0.7, ls=":")
    for ax in (b, c): plt.setp(ax.get_xticklabels(), visible=False)
    # rechts: H en I/S tegen de tijd
    for ax, y, yl, lab, vz in ((h1, Hs, (0, 6), T("ribbelhoogte H (mm)", "ripple height H (mm)"), float(V["Hb"])),
                               (h2, IS, (0.9, 2.2), T("loef / lij  I/S", "stoss / lee  I/S"), float(V["Ib"]) / float(V["Sb"]))):
        ax.plot(tijd, y, color="0.6", lw=1.2); ax.axhline(vz, color="0.55", lw=1, ls="--"); ax.set_ylim(*yl); ax.set_xlim(0, 22); ax.set_ylabel(lab)
        if t < 60: ax.plot(t, y[k], "o", color="k", ms=7)
        ax.text(21.5, vz, T("60–70 min", "60–70 min"), fontsize=8, ha="right", va="bottom", color="0.4")
    h2.set_xlabel(T("tijd (min)", "time (min)"))
    tt = T(f"{t - 0.5:.1f}–{t + 0.5:.1f} min", f"{t - 0.5:.1f}–{t + 0.5:.1f} min") if t < 60 else T("60–70 min (verzadigd)", "60–70 min (mature)")
    fig.suptitle(T(f"Wind en neerdalende korrels boven de gemiddelde ribbel tijdens de groei vanaf een vlak bed (minimaal model, 4 zaden)\n"
                   f"{tt}:  L {float(d['Ib']) + float(d['Sb']):.0f} mm,  H {float(d['Hb']):.1f} mm,  I/S {float(d['Ib']) / float(d['Sb']):.2f}"
                   + (f",  ribbeldrempels × {np.mean(d['RR']):.2f}" if t < 60 else ""),
                   f"Wind and descending grains over the mean ripple during growth from a level bed (minimal model, 4 seeds)\n"
                   f"{tt}:  L {float(d['Ib']) + float(d['Sb']):.0f} mm,  H {float(d['Hb']):.1f} mm,  I/S {float(d['Ib']) / float(d['Sb']):.2f}"
                   + (f",  ripple thresholds × {np.mean(d['RR']):.2f}" if t < 60 else "")), fontsize=11.5, y=0.995)
    fig.savefig(os.path.join(MAP, f"{k:03d}.png"), dpi=135)   # scherper beeld voor de MP4
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0); beelden.append(Image.open(buf).convert("RGB"))
duur = [1600] + [350] * (len(beelden) - 3) + [1600, 4000]
pal = [im.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for im in beelden]
uit = os.path.join(HIER, "animatie_mechanisme" + ("_en" if EN else "") + ".gif")
pal[0].save(uit, save_all=True, append_images=pal[1:], duration=duur, loop=0, optimize=True)
beelden[len(beelden) // 3].save(os.path.join(ST, "mechanisme_anim", "controle_beeld" + ("_en" if EN else "") + ".png"))
print("geschreven", uit, len(beelden), "beelden")
# MP4 (H.264, 20 beelden/s, zelfde duren; voor Zenodo en aanvullend materiaal), via AVFoundation: figuren/png_naar_mp4.swift
open(os.path.join(MAP, "duren.txt"), "w").write("\n".join(map(str, duur)) + "\n")
if not shutil.which("swift"): print("no swift (macOS): MP4 skipped"); shutil.rmtree(MAP); raise SystemExit   # release 1.3.2
subprocess.run(["swift", os.path.join(HIER, "png_naar_mp4.swift"), MAP, os.path.join(MAP, "duren.txt"),
                os.path.join(HIER, "animatie_mechanisme" + ("_en" if EN else "") + ".mp4"), "20"], check=True)
shutil.rmtree(MAP)
