"""Figuur 'essentie' voor het korte artikel (30 nov. 2026, vraag Brugmans): wat het model berekent, wat het trekt,
wat het oplegt en wat geijkt is, rond één ribbel. Schematisch: vorm naar _OAL (L 140, H 6.1, I/S ~2), hoogte 5 x overdreven.
Uitvoer: figuren/figuur_essentie.png; met argument en: figuren/figuur_essentie_en.png (Engelse labels)."""
import os, sys, numpy as np, matplotlib
EN = len(sys.argv) > 1 and sys.argv[1] == "en"
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

BER, TOE, OPL, GEY = "#0072B2", "#E69F00", "#009E73", "#D55E00"   # Okabe-Ito
L, H, I = 140.0, 6.1, 93.0          # mm; kam op x = I
OV = 5.0                            # overdrijving hoogte


def bed(x):
    x = np.mod(x, L)
    return np.where(x <= I, H * (0.5 - 0.5 * np.cos(np.pi * x / I)) ** 1.15,
                    H * (0.5 + 0.5 * np.cos(np.pi * (x - I) / (L - I))) ** 0.8)


x = np.linspace(-20, L + 25, 900)
zb = bed(x) * OV
fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
ax.fill_between(x, -16, zb, color="#e9dcc0", zorder=1)
ax.plot(x, zb, color="#8a6d3b", lw=1.6, zorder=2)


def nr(xp, yp, n, k):
    ax.text(xp, yp, str(n), fontsize=9, color="white", ha="center", va="center", fontweight="bold", zorder=8,
            bbox=dict(boxstyle="circle,pad=0.22", fc=k, ec="none"))


# zone dicht bij het bed, bovenloef -> bovenlij (de kern)
xs = np.linspace(I - 40, I + 22, 200)
ax.fill_between(xs, bed(xs) * OV, bed(xs) * OV + 10, color=OPL, alpha=0.15, zorder=1.5)
ax.text(I - 9, 3, "zand dicht bij het bed\nvan bovenloef naar bovenlij", color="#00664a", fontsize=9.5,
        ha="center", va="center", fontweight="bold", zorder=3)

# windfactor f(x) (opgelegd), maximum vlak voor de kam
fx = 1 + 0.35 * np.cos(2 * np.pi * (x - (I - 10)) / L)
yb = 60
ax.plot(x, yb + 20 * (fx - 1), color=OPL, lw=2.2, ls="--", zorder=3)
ax.annotate("", xy=(I - 10, yb + 20 * 0.35 + 1), xytext=(I - 10, yb + 20 * 0.35 + 8),
            arrowprops=dict(arrowstyle="-|>", color=OPL, lw=1.4))
ax.text(I - 10, yb + 20 * 0.35 + 9, "maximum vlak voor de kam", color=OPL, fontsize=8.3, ha="center", va="bottom")
ax.text(-17, yb - 9, "windversnelling\nover de ribbel", color=OPL, fontsize=8.3, va="top")
nr(-12, yb + 1, 1, OPL)

# windpijl
ax.add_patch(FancyArrowPatch((-15, 96), (22, 96), arrowstyle="-|>", mutation_scale=18, lw=2, color="0.25"))
ax.text(-15, 99, "wind", fontsize=10, color="0.25")


def boog(x0, x1, top, kleur, lw=1.6):
    t = np.linspace(0, 1, 80); xx = x0 + (x1 - x0) * t
    z0, z1 = bed(np.array([x0]))[0] * OV, bed(np.array([x1]))[0] * OV
    zz = z0 + (z1 - z0) * t + top * np.sin(np.pi * t ** 1.25) ** 1.0 * (1 - 0.35 * t)
    ax.plot(xx[:-6], zz[:-6], color=kleur, lw=lw, zorder=4)
    ax.add_patch(FancyArrowPatch((xx[-7], zz[-7]), (xx[-1], zz[-1]), arrowstyle="-|>", mutation_scale=11, color=kleur, lw=lw, zorder=4, shrinkA=0, shrinkB=0))
    return xx, zz


xx, zz = boog(30, L + 22, 95, BER, lw=1.3)
ax.text(xx[44], zz[44] + 3, "lange sprong", color=BER, fontsize=8.3, ha="center", va="bottom")
nr(xx[44] - 14, zz[44] + 5, 2, BER)
for a, b, t in ((I - 34, I + 8, 10), (I - 22, I + 14, 8)):
    boog(a, b, t, BER, lw=1.9)
ax.text(I - 40, 33, "lage sprongen", color=BER, fontsize=8.3, ha="right", va="center")
nr(I - 37, 33, 2, BER)

# inslag met terugkaatsen en wegslaan (toeval)
xi = 22.0; zi = bed(np.array([xi]))[0] * OV
ax.plot([xi], [zi], "o", color=TOE, ms=6, zorder=5)
boog(xi, xi + 12, 4, TOE, lw=1.4); boog(xi, xi + 6, 2.5, TOE, lw=1.4)
ax.text(xi - 3, zi + 9, "inslag: terugkaatsen\nen wegslaan", color=TOE, fontsize=8.3, ha="right", va="bottom")
nr(xi - 1, zi + 13.5, 3, TOE)

# kruipen (4) en voortglijden (5) aan het oppervlak
for (a, b), n in (((I - 30, I - 18), 4), ((I - 12, I + 4), 5)):
    xx = np.linspace(a, b, 40); zz = bed(xx) * OV + 1.2
    ax.plot(xx[:-3], zz[:-3], color=OPL, lw=2.6, zorder=4)
    ax.add_patch(FancyArrowPatch((xx[-4], zz[-4]), (xx[-1], zz[-1]), arrowstyle="-|>", mutation_scale=12, color=OPL, lw=2.4, zorder=4))
    nr((a + b) / 2, bed(np.array([(a + b) / 2]))[0] * OV - 4.5, n, OPL)
ax.text(I - 24, bed(np.array([I - 24]))[0] * OV - 10, "kruipen", color="#00664a", fontsize=8.3, ha="center", va="top", zorder=3)
ax.text(I - 4, bed(np.array([I - 4]))[0] * OV - 10, "voortglijden", color="#00664a", fontsize=8.3, ha="center", va="top", zorder=3)

# lawine in de lij
xl = I + 27; z1, z2 = bed(np.array([xl]))[0] * OV + 0.8, bed(np.array([xl + 10]))[0] * OV + 0.8
ax.annotate("", xy=(xl + 10, z2), xytext=(xl, z1), arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.6))
ax.text(xl + 9, z1 + 2, "vallen bij\nde rusthoek", color="0.35", fontsize=8.3, va="bottom")
nr(xl + 6, z1 + 1, 6, "0.45")

# windknip (12 gr, meetkundige regel; eerder inslagschaduw genoemd): alleen waar de lij steiler is dan 12 gr; voortglijden begint daar niet en stopt erin
x8 = I + 9; z8 = bed(np.array([x8]))[0] * OV
ax.annotate("", xy=(x8, z8 - 0.5), xytext=(I + 37, -2), arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.0), zorder=6)
ax.text(I + 40, -4.5, "windknip: waar de lij\nsteiler is dan 11-17\u00b0; voortglijden stopt", color="0.35", fontsize=8.0, ha="left", va="center", zorder=6)
nr(I + 37, -4.5, 8, "0.45")

# geijkt: kruipsterkte en wandhoogte
ax.text(L - 6, -8.5, "geijkt: kruipsterkte p$_{cr}$ (bij 4)\nen wandhoogte 2 lagen (rooster)", color=GEY, fontsize=8.3, ha="right", va="top")
nr(L - 2, -11, 7, GEY)

# legenda
for i, (k, t) in enumerate(((BER, "berekend (mechanica)"), (TOE, "getrokken (gemeten verdeling)"),
                            (OPL, "opgelegd windveld of regel"), ("0.45", "regel zonder kracht"), (GEY, "geijkt"))):
    ax.plot([-18 + 38 * i], [-22], "s", color=k, ms=9, clip_on=False)
    ax.text(-15 + 38 * i, -22, t, fontsize=8.0, va="center", color=k)
ax.text(L + 25, -28, "schematisch; hoogte 5 x overdreven; vorm naar het opgeruimde model (L 140 mm, H 6 mm); nummers: zie de tabel",
        fontsize=7.4, color="0.4", ha="right", va="center")

ax.set_xlim(-20, L + 25); ax.set_ylim(-16, 104); ax.axis("off")
TR = {"zand dicht bij het bed\nvan bovenloef naar bovenlij": "near-bed sand\nfrom upper stoss to upper lee",
      "maximum vlak voor de kam": "maximum just upwind of the crest", "windversnelling\nover de ribbel": "wind acceleration\nover the ripple",
      "lange sprong": "long jump", "lage sprongen": "low jumps", "inslag: terugkaatsen\nen wegslaan": "impact: rebound\nand ejection",
      "kruipen": "creep", "voortglijden": "wind-driven sliding", "vallen bij\nde rusthoek": "avalanching at\nthe angle of repose",
      "windknip: waar de lij\nsteiler is dan 11-17\u00b0; voortglijden stopt": "wind cut-off: where the lee is\nsteeper than 11-17\u00b0; sliding stops",
      "geijkt: kruipsterkte p$_{cr}$ (bij 4)\nen wandhoogte 2 lagen (rooster)": "calibrated: creep strength p$_{cr}$ (of 4)\nand wall height 2 layers (grid)",
      "berekend (mechanica)": "computed (mechanics)", "getrokken (gemeten verdeling)": "drawn (measured distribution)",
      "opgelegd windveld of regel": "imposed wind field or rule", "regel zonder kracht": "rule without force", "geijkt": "calibrated",
      "schematisch; hoogte 5 x overdreven; vorm naar het opgeruimde model (L 140 mm, H 6 mm); nummers: zie de tabel":
      "schematic; height exaggerated 5 x; shape after the minimal model (L 140 mm, H 6 mm); numbers: see the caption"}
if os.environ.get("TERMEN") == "2":   # 11 dec.: termen gelijkgetrokken in de preprint (review ChatGPT); standaard ongewijzigd
    TR.update({"lange sprong": "high trajectory", "lage sprongen": "low trajectories",
               "windversnelling\nover de ribbel": "wind modulation\nover the ripple",
               "windknip: waar de lij\nsteiler is dan 11-17\u00b0; voortglijden stopt": "shelter rule: where the lee is\nsteeper than 11-17\u00b0; sliding stops",
               "geijkt: kruipsterkte p$_{cr}$ (bij 4)\nen wandhoogte 2 lagen (rooster)": "calibrated: pushes per impact p$_{cr}$ (of 4)\nand wall height 2 layers (grid)"})
if EN:
    for t_ in ax.texts:
        t_.set_text(TR.get(t_.get_text(), t_.get_text()))
fig.tight_layout()
uit = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuur_essentie_en.png" if EN else "figuur_essentie.png")   # release 1.3
fig.savefig(uit, bbox_inches="tight")
print(uit)
