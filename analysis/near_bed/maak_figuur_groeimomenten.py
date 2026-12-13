"""13 dec. 2026 (vraag Brugmans; LEESMIJ 13 dec., beschrijvend): overzicht van wind en neerdalende korrels op de gemiddelde ribbel tijdens de groei.
Leest startscripts/mechanisme_<moment>.npz (geschreven door maak_figuur_mechanisme.py met MECH_UIT) en zet per moment langs de ribbel:
gemiddeld profiel, windfactor, inslagen, weggeslagen korrels en weggeslagen per inslag. Afstand tot de kam in mm (ware maat, ribbels verschillen in grootte).
TAAL=en: Engelse versie."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HIER = os.path.dirname(os.path.abspath(__file__)); ST = os.environ.get("OUT", ".")   # release 1.3.2: intermediate files in OUT
EN = os.environ.get("TAAL", "nl") == "en"
def T(nl, en): return en if EN else nl
MOM = [("g02", "2–3 min"), ("g05", "4–6 min"), ("g10", "9–11 min"), ("g20", "19–21 min"), ("verzadigd", T("60–70 min (verzadigd)", "60–70 min (mature)"))]
KL = ["#c6dbef", "#6baed6", "#2171b5", "#08306b", "#000000"]
fig, axs = plt.subplots(6, 1, figsize=(12, 17), sharex=True, gridspec_kw=dict(height_ratios=[1.0, 1, 1, 1, 1, 1]))
rij = []
for (m, lab), kl in zip(MOM, KL):
    d = np.load(os.path.join(ST, f"mechanisme_{m}.npz")); xc, zc = d["xc"], d["zc"]; Ib, Sb = float(d["Ib"]), float(d["Sb"])
    X = np.concatenate([[-Ib], xc, [Sb]]); Z = np.concatenate([[0], zc, [0]])
    rate = d["rate"]; tot = rate.sum(1); ejr = (rate * d["ej"]).sum(1); IB = d["IB"]; per = IB[:, :, 5].sum(1) / np.maximum(IB[:, :, 0].sum(1), 1)
    w = np.concatenate([np.full(len(xc) // 2, Ib / (len(xc) // 2)), np.full(len(xc) // 2, Sb / (len(xc) // 2))])   # mm per vak
    gem = (tot * w).sum() / w.sum()
    lw = 2.2 if m == "verzadigd" else 1.6
    lab2 = f"{lab}: L {Ib + Sb:.0f} mm, H {float(d['Hb']):.1f} mm, I/S {Ib / Sb:.2f} (n {int(d['n'])})"
    axs[0].plot(X, Z, color=kl, lw=lw, label=lab2)
    axs[1].plot(d["xr"], d["f"], color=kl, lw=lw)
    axs[2].step(xc, tot, where="mid", color=kl, lw=lw)
    axs[3].step(xc, tot / gem, where="mid", color=kl, lw=lw)
    axs[4].step(xc, ejr, where="mid", color=kl, lw=lw)
    axs[5].plot(xc, per, color=kl, lw=lw)
    kam = np.argmin(abs(xc)); rij.append((lab, Ib + Sb, float(d["Hb"]), d["f"][np.argmin(abs(d["xr"]))], tot[kam] / gem, ejr[kam], per[kam]))
TIT = [T("(a) gemiddeld profiel (hoogte boven het benedenwindse dal; verticaal overdreven)", "(a) mean profile (height above the downwind trough; vertically exaggerated)"),
       T("(b) windfactor (gemiddeld over de echte bedden)", "(b) wind factor (mean over the actual beds)"),
       T("(c) inslagen per mm bed per minuut (alle sprongklassen)", "(c) impacts per mm of bed per minute (all hop classes)"),
       T("(d) inslagen ten opzichte van het gemiddelde over de ribbel", "(d) impacts relative to the mean over the ripple"),
       T("(e) weggeslagen korrels per mm bed per minuut", "(e) ejected grains per mm of bed per minute"),
       T("(f) weggeslagen per inslag", "(f) ejected per impact")]
YL = [T("hoogte (mm)", "height (mm)"), T("windfactor", "wind factor"), T("per mm per min", "per mm per min"), T("relatief", "relative"),
      T("per mm per min", "per mm per min"), T("per inslag", "per impact")]
for ax, t, yl in zip(axs, TIT, YL):
    ax.set_title(t, fontsize=10, loc="left"); ax.set_ylabel(yl); ax.axvline(0, color="0.6", lw=0.7, ls=":")
axs[0].legend(fontsize=8.5, loc="upper left"); axs[1].axhline(1, color="0.6", lw=0.8); axs[3].axhline(1, color="0.6", lw=0.8)
axs[-1].set_xlabel(T("afstand tot de kam (mm); links het bovenwindse dal, rechts het benedenwindse dal; wind van links naar rechts",
                     "distance from the crest (mm); upwind trough on the left, downwind trough on the right; wind from left to right"))
fig.suptitle(T("Wind en neerdalende korrels op de gemiddelde ribbel tijdens de groei (minimaal model, vlak bed, 4 zaden)",
               "Wind and descending grains on the mean ripple during growth (minimal model, level bed, 4 seeds)"), fontsize=12.5)
plt.tight_layout(rect=(0, 0, 1, 0.985)); plt.savefig(os.path.join(HIER, "figuur_groeimomenten" + ("_en" if EN else "") + ".png"), dpi=140)
print(f"{'moment':24s} {'L':>5s} {'H':>5s} {'f kam':>6s} {'insl kam/gem':>12s} {'wegsl kam':>9s} {'per insl kam':>12s}")
for r in rij: print(f"{r[0]:24s} {r[1]:5.0f} {r[2]:5.1f} {r[3]:6.2f} {r[4]:12.2f} {r[5]:9.0f} {r[6]:12.2f}")
