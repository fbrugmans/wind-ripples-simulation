"""13 dec. 2026 (vraag Brugmans): hoogtebalans per proces in het minimale model _OAL (maatgrensruns, analyse_hoogtebalans.py -> startscripts/hoogtebalans.npz).
Per proces de relatieve groei van het reliëf in de hoofdband 100-200 mm tegen het reliëf (rms) in die band, voor ribbels die van onder groeien (_MGV)
en ribbels die boven de eindtoestand beginnen (_MG143, _MGH). Gemiddelde van 4 zaden per tijdvenster; beschrijvend. TAAL=en: Engelse versie (figuur_hoogtebalans_en.png)."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HIER = os.path.dirname(os.path.abspath(__file__)); D = np.load(os.path.join(os.environ.get("OUT", "."), "hoogtebalans.npz"))   # release 1.3.2
PROC = list(D["proc"]); ZADEN = (271, 272, 273, 274)
EN = os.environ.get("TAAL", "nl") == "en"
def T(nl, en): return en if EN else nl
VENSTERS = [(0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120)]
REEKS = [("MGV", T("vlak bed: groeit van onder", "level bed: grows from below"), "#2b6cb5"), ("MG143", T("sinus 143 mm, kam–dal 6 mm", "sinusoid 143 mm, crest–trough 6 mm"), "#e08a1e"),
         ("MGH", T("sinus 143 mm, kam–dal 12 mm", "sinusoid 143 mm, crest–trough 12 mm"), "#9b1d20")]


def vensters(r):
    V = [D[f"{r}_{z}"] for z in ZADEN]; uit = []
    for a, b in (VENSTERS[1:] if r == "MGH" else VENSTERS):   # _MGH eerste 30 s apart (zakt van 12 naar ~4 mm; zie tekst in (d))
        rows = [v[(v[:, 0] > a) & (v[:, 0] <= b)] for v in V]; rows = [x for x in rows if len(x)]
        if rows: uit.append(np.concatenate(rows).mean(0))
    A = np.array(uit)                                          # kolommen: t, rms, 5 processen
    return A[:, 1], np.column_stack([A[:, 2:], A[:, 5] + A[:, 6], A[:, 2:].sum(1)])


PANELEN = [(0, T("kruipen (geduwd door inslagen)", "impact creep"), (-5, 28)), (1, T("voortglijden door de wind", "wind-driven sliding"), (-4, 14)), (2, T("lawines", "avalanching"), (-12, 2)),
           (6, T("totaal (som van alle processen)", "total (sum of all processes)"), (-22, 52)), (3, T("landen van korrels uit de lucht", "landing of airborne grains"), (-48, 85)),
           (4, T("wegslaan door inslaande korrels", "ejection by impacting grains"), (-115, 70)), (5, T("landen + wegslaan (uitwisseling met de lucht)", "landing + ejection (exchange with the air)"), (-36, 26))]
fig, axs = plt.subplots(2, 4, figsize=(17, 8.8)); axs = axs.ravel()
EIND = 1.52
data = {r: vensters(r) for r, _, _ in REEKS}
for n, (j, titel, yl) in enumerate(PANELEN):
    ax = axs[n]
    ax.axhline(0, color="0.55", lw=0.8); ax.axvline(EIND, color="0.4", lw=1, ls="--")
    for r, lab, kl in REEKS:
        x, Y = data[r]; y = Y[:, j]
        ax.plot(x, np.clip(y, *yl), "-", color=kl, lw=1.6, marker="o", ms=4, label=lab, zorder=3)
        ax.plot(x[0], np.clip(y[0], *yl), marker="s", ms=7, mfc="white", mec=kl, mew=1.6, zorder=4)
        for xi, yi in zip(x, y):
            if yi > yl[1] or yi < yl[0]:
                ax.plot(xi, np.clip(yi, *yl), marker="^" if yi > yl[1] else "v", ms=9, color=kl, zorder=5)
                ax.annotate(f"{yi:+.0f}", (xi, np.clip(yi, *yl)), xytext=(6, -12 if yi > yl[1] else 4), textcoords="offset points", fontsize=8, color=kl)
    ax.set_ylim(*yl); ax.set_xlim(0, 1.95); ax.set_title(f"({'abcdefgh'[n]}) {titel}", fontsize=10.5, loc="left")
    if n % 4 == 0: ax.set_ylabel(T("groeitempo van het reliëf σ (per uur)\nreliëf ∝ e^(σ t); + hoger, − lager", "growth rate of relief σ (per hour)\nrelief ∝ e^(σ t); + higher, − lower"))
    if n >= 4 or n == 3: ax.set_xlabel(T("rms van het bed in de band 100–200 mm (mm)", "bed rms in the 100–200 mm band (mm)"))
    if n < 4:   # bovenas: dezelfde maat als kam-dalhoogte van een sinus (2 wortel 2 x rms)
        sec = ax.secondary_xaxis("top", functions=(lambda r: 2 * np.sqrt(2) * r, lambda h: h / (2 * np.sqrt(2))))
        sec.set_xticks([0, 1, 2, 3, 4, 5]); sec.tick_params(labelsize=8)
        sec.set_xlabel(T("kam–dalhoogte van een sinus met dit rms (mm)", "crest–trough height of a sinusoid with this rms (mm)"), fontsize=8.5)
    if n != 3: ax.text(EIND - 0.03, yl[1] - 0.04 * (yl[1] - yl[0]), T("eindtoestand\n(ribbelhoogte\nH ≈ 6 mm)", "final state\n(ripple height\nH ≈ 6 mm)"), fontsize=8, color="0.3", ha="right", va="top")
axs[3].legend(fontsize=8.5, loc="upper right", title=T("open vierkant = begin", "open square = start"), title_fontsize=8)
axs[3].text(0.04, 0.04, T("12 mm, eerste 30 s (zakt in tot ~4 mm):\ntotaal −377, wegslaan −691, landen +374,\nkruipen −75, lawines +22, voortglijden −6",
            "12 mm, first 30 s (collapses to ~4 mm):\ntotal −377, ejection −691, landing +374,\ncreep −75, avalanching +22, sliding −6"),
            transform=axs[3].transAxes, fontsize=7.8, color="#9b1d20")
# (h) staven: drie toestanden
ax = axs[7]
def gem(r, a, b):
    V = [D[f"{r}_{z}"] for z in ZADEN]; X = np.concatenate([v[(v[:, 0] > a) & (v[:, 0] <= b)] for v in V]); return X[:, 1].mean(), X[:, 2:].mean(0)
TOEST = [(T("groeiend\nvlak bed\n5–10 min", "growing\nlevel bed\n5–10 min"), [gem("MGV", 5, 10)]), (T("eind-\ntoestand\n60–120 min", "final\nstate\n60–120 min"), [gem(r, 60, 120) for r, _, _ in REEKS]),
         (T("boven de eind-\ntoestand, sinus\n6 mm, 0.5–2 min", "above the final\nstate, sinusoid\n6 mm, 0.5–2 min"), [gem("MG143", 0.5, 2)])]
KL = ["#4c9a2a", "#8fbf4a", "#8a6d3b", "#5b8fd1", "#c0504d"]; NAMEN = [T("kruipen", "creep"), T("voortglijden", "sliding"), T("lawines", "avalanching"), T("landen", "landing"), T("wegslaan", "ejection")]
bw = 0.15
for s, (lab, L) in enumerate(TOEST):
    rms = np.mean([l[0] for l in L]); v = np.mean([l[1] for l in L], axis=0)
    for p in range(5): ax.bar(s + (p - 2) * bw, v[p], bw, color=KL[p], label=NAMEN[p] if s == 0 else None)
    ax.plot([s - 2.6 * bw, s + 2.6 * bw], [v.sum()] * 2, color="k", lw=2.2, label=T("totaal", "total") if s == 0 else None)
    ax.text(s, 72, f"rms {rms:.2f}", ha="center", fontsize=8.5, color="0.3")
ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([t[0] for t in TOEST], fontsize=8.5); ax.set_ylim(-100, 80)
ax.set_title(T("(h) balans in drie toestanden", "(h) balance in three states"), fontsize=10.5, loc="left"); ax.legend(fontsize=7.5, ncol=2, loc="lower left")
if EN:
    fig.suptitle("What limits ripple height: contribution of each process to the growth of relief, below and above the final state "
                 "(minimal model, 4 seeds; wind from left to right)", fontsize=12)
    voet = ("Vertical: growth rate σ = (bed change by the process, weighted by the bed itself) / variance of the bed, in the 100–200 mm band; a ripple that only migrates counts 0; the sum is 0 in the final state.\n"
            "If relief grows as e^(σ t), σ is the value on the axis: +15 per hour = relief grows e-fold (2.7 ×) in 60/15 = 4 min, doubles in 2.8 min, grows ~25% per minute (if that process acted alone); −6 per hour = ~10% lower per minute.\n"
            "Horizontal: bed rms in the same band, because σ refers to it and because it exists before ripples can be recognised; top axis: the same measure as crest–trough height of a sinusoid (2√2 × rms).\n"
            "Ripple height H = crest to downwind trough (as in Brugmans, 1983), averaged over recognisable ripples (H ≥ 2.5 mm); H exceeds the sinusoid value on the top axis (final state 6 against 4.3 mm), "
            "because the ripples are irregular and only distinct ripples count.")
else:
    fig.suptitle("Wat de ribbelhoogte begrenst: bijdrage per proces aan de groei van het reliëf, onder en boven de eindtoestand "
                 "(minimaal model, 4 zaden; wind van links naar rechts)", fontsize=12)
    voet = ("Verticaal: groeitempo σ = (bedverandering door het proces, gewogen met het bed zelf) / variantie van het bed, in de band 100–200 mm; een ribbel die alleen verschuift telt 0; de som is 0 in de eindtoestand.\n"
            "Als het reliëf groeit als e^(σ t), is σ het getal op de as: +15 per uur = het reliëf wordt in 60/15 = 4 min e-maal (2,7 x) zo groot, verdubbelt in 2,8 min, groeit ~25 % per minuut (als dat proces alleen werkte); −6 per uur = ~10 % lager per minuut.\n"
            "Horizontaal: rms van het bed in dezelfde band, omdat σ daarop betrokken is en omdat het ook bestaat vóór er herkenbare ribbels zijn; bovenas: dezelfde maat als kam–dalhoogte van een sinus (2√2 × rms).\n"
            "Ribbelhoogte H = kam tot benedenwinds dal (als in 1983), gemiddeld over de herkenbare ribbels (H ≥ 2,5 mm); "
            "H ligt hoger dan de sinuswaarde op de bovenas (eindtoestand 6 tegen 4,3 mm), omdat de ribbels onregelmatig zijn en alleen duidelijke ribbels meetellen.")
fig.text(0.5, 0.005, voet, ha="center", fontsize=8.3, color="0.25")
plt.tight_layout(rect=(0, 0.085, 1, 0.96)); plt.savefig(os.path.join(HIER, "figuur_hoogtebalans_en.png" if EN else "figuur_hoogtebalans.png"), dpi=150)
print("klaar")
