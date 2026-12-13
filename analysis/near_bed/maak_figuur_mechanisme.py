"""13 dec. 2026 (vraag Brugmans): wind en neerdalende korrels boven het gemiddelde dwarsprofiel van verzadigde ribbels in het minimale model _OAL (LEESMIJ 13 dec.; beschrijvend).
Gemiddeld profiel: ribbels (H >= 2.5 mm, prominentie 3 mm) in _IB (= _OAL + teller ib), 60-70 min, opnamen van 5 s, 4 zaden; loef (dal -> kam) en lij (kam -> dal) elk in 30 vakken,
op ware schaal gezet met de gemiddelde loeflengte I en lijlengte S.
Wind: zoals het model hem oplegt: u(x, z) = U(z - h(x)) f(x), langs de x-as (in _OAL geen verticale component, STROOM=0); f = sqrt(1 + d) met d uit A(k), B(k) (z0 0.1 mm), bed gladgestreken over 5 kolommen,
filter 2 mm, maal het plafond 107 / (107 - h); berekend op een rij van 8 gemiddelde ribbels. U(z) = domeinprofiel met terugwerking van de korrels uit de uitleesrun _WP (TPTEL, 60-70 min),
opnieuw opgebouwd als profiel_bij in wind_korrel.c (logwet, tf = u*^2 - tp / rho_a); zonder _WP: logprofiel zonder korrels (alleen om te proberen).
Neerdalende korrels: per baanklasse (hoogste punt boven het plaatselijke bed < 1, 1-5, 5-20, >= 20 mm) de gemiddelde inslagsnelheid en daalhoek t.o.v. de x-as (teller ib), als pijl die op het bed eindigt;
dikte van de pijl naar het aantal inslagen per mm per min.
Gebruik: python3 figuren/maak_figuur_mechanisme.py <ontwikkel/kambaan>   (TAAL=en: Engelse versie, figuur_mechanisme_en.png)"""
import os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
HIER = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HIER)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "model"))   # release 1.3.2: analysis/measure.py, model/ripple_measure.py
import measure as M, ripple_measure as RM
MAP = sys.argv[1]; ZADEN = (271, 272, 273, 274); NB = 30; DX = 0.4
# 13 dec.: groeimomenten (LEESMIJ 13 dec.): MECH_RUN (IB of GR), venster MECH_T0..MECH_T1 (s), drempels meegeschaald met het reliëf (MECH_SCHAAL=1),
# vaste kleurschaal MECH_VMAX, uitvoernaam MECH_UIT; standaard = de verzadigde ribbel 60-70 min uit _IB.
RUN = os.environ.get("MECH_RUN", "IB"); T0 = float(os.environ.get("MECH_T0", "3600")); T1 = float(os.environ.get("MECH_T1", "4200"))
SCHAAL = os.environ.get("MECH_SCHAAL", "0") == "1"; VMAX = float(os.environ.get("MECH_VMAX", "0") or 0); UIT = os.environ.get("MECH_UIT", "")
TAAL = os.environ.get("TAAL", "nl"); EN = TAAL == "en"
def T(nl, en): return en if EN else nl
KLAS = ["< 1 mm", "1–5 mm", "5–20 mm", "≥ 20 mm"]; KKL = ["#9e9e9e", "#5b8fd1", "#e08a1e", "#9b1d20"]

_FA = (1.0702, 0.093069, 0.10838, 0.024835, 0.041603, 0.0010625); _FB = (0.036989, 0.15765, 0.11518, 0.0020249, 0.0028725, 0.00053483)
def ab_fit(e):
    R = np.log(2 * np.pi / e); a, b = _FA, _FB
    return 2 + (a[0] + a[1]*R + a[2]*R**2 + a[3]*R**3) / (1 + a[4]*R**2 + a[5]*R**4), (b[0] + b[1]*R + b[2]*R**2 + b[3]*R**3) / (1 + b[4]*R**2 + b[5]*R**4)
def factor_bed(hmm, dx_mm=DX):
    """windfactor zoals run_fetch.py hem oplegt: bed (mm) gladgestreken over 5 kolommen, A(k), B(k) met z0 0.1 mm, filter 2 mm, plafond 107 / (107 - h)"""
    n = hmm.size; k5 = np.ones(5) / 5; hz = np.convolve(np.concatenate([hmm[-5:], hmm, hmm[:5]]), k5, "same")[5:-5] * 1e-3
    k = 2 * np.pi * np.fft.rfftfreq(n, d=dx_mm * 1e-3); kk = np.abs(k); Af, Bf = ab_fit(np.where(kk > 0, kk * 1e-4, 1.0))
    d = np.fft.irfft(np.where(kk > 0, Af * kk + 1j * Bf * k, 0) * np.exp(-0.5 * (k * 2e-3) ** 2) * np.fft.rfft(hz - hz.mean()), n=n)
    hm_ = hz * 1e3 - hz.mean() * 1e3; return np.sqrt(np.maximum(1 + d, 0)) * 107.0 / (107.0 - hm_)
# ---------- gemiddeld profiel en inslagen per vak ----------
Hs = {s: np.zeros(NB) for s in ("loef", "lij")}; Fs = {s: np.zeros(NB) for s in ("loef", "lij")}; Ns = {s: np.zeros(NB) for s in ("loef", "lij")}
IBs = {s: np.zeros((NB, 4, 6)) for s in ("loef", "lij")}; Is, Ss, Hr, RR = [], [], [], []
for z in ZADEN:
    q = np.load(os.path.join(MAP, f"c23_z{z}_{RUN}.npz")); dz = float(q["dz"]); ibt = q["ibt"].astype(float); ib = q["ib"].astype(float); H = q["ibh"].astype(float) * dz; N = H.shape[1]; x = np.arange(N) * DX
    rr = 1.0
    if SCHAAL:   # r = rms gladgestreken bed in het venster / rms in 60-70 min (_IB, zelfde zaad)
        rmsv = lambda hh, tt, a, b: np.mean([np.std(M.smooth(h_)) for h_, t_ in zip(hh, tt) if a < t_ <= b])
        qi = np.load(os.path.join(MAP, f"c23_z{z}_IB.npz")); rr = rmsv(q["h"] * dz, q["t"], T0, T1) / rmsv(qi["h"] * float(qi["dz"]), qi["t"], 3600, 4200)
        RR.append(rr)
    for i in range(1, H.shape[0]):
        if not (T0 < ibt[i] - 5 + 1e-6 and ibt[i] <= T1 + 1e-6): continue
        fb = factor_bed(0.5 * (H[i - 1] + H[i]))
        hm = M.smooth(0.5 * (H[i - 1] + H[i])); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=3.0 * rr)
        for r in rip:
            if r["H"] < 2.5 * rr: continue
            S = int((r["t"] - r["c"]) % N); I = int((r["c2"] - r["t"]) % N); Is.append(I * DX); Ss.append(S * DX); Hr.append(r["H"])
            ht = hm[r["t"]]
            for s, kol, fr in (("lij", (r["c"] + np.arange(0, S)) % N, np.arange(S) / S), ("loef", (r["t"] + np.arange(0, I)) % N, np.arange(I) / I)):
                b = np.minimum((fr * NB).astype(int), NB - 1)
                np.add.at(Hs[s], b, hm[kol] - ht); np.add.at(Fs[s], b, fb[kol]); np.add.at(Ns[s], b, 1)
                for q_ in range(NB):
                    m_ = b == q_
                    if m_.any(): IBs[s][q_] += ib[i][:, :, kol[m_]].sum(2)
Ib, Sb, Hb = np.mean(Is), np.mean(Ss), np.mean(Hr)
xl = -Ib + (np.arange(NB) + 0.5) / NB * Ib; xs = (np.arange(NB) + 0.5) / NB * Sb
X = np.concatenate([xl, xs]); Z = np.concatenate([Hs["loef"] / Ns["loef"], Hs["lij"] / Ns["lij"]])
NK = np.concatenate([Ns["loef"], Ns["lij"]]); IB = np.concatenate([IBs["loef"], IBs["lij"]])
X = np.concatenate([[-Ib], X, [Sb]]); Z = np.concatenate([[0.0], Z, [0.0]])     # dal aan beide kanten op 0
xc, zc = X[1:-1], Z[1:-1]
rate = IB[:, :, 0] / (NK[:, None] * DX) / (5 / 60)                          # inslagen per mm per min per klasse
vv = IB[:, :, 1] / np.maximum(IB[:, :, 0], 1); al = IB[:, :, 2] / np.maximum(IB[:, :, 0], 1); ej = IB[:, :, 5] / np.maximum(IB[:, :, 0], 1)
print(f"gemiddelde ribbel: I {Ib:.1f} mm, S {Sb:.1f} mm, L {Ib + Sb:.1f} mm, H {Hb:.2f} mm (n = {len(Hr)}); kam van het profiel {Z.max():.2f} mm")

# ---------- wind ----------
L = Ib + Sb; n1 = int(round(L / DX)); xr = np.arange(n1) * DX - Ib; hr = np.interp(xr, X, Z)
FX = np.concatenate([Fs["loef"] / Ns["loef"], Fs["lij"] / Ns["lij"]]); fe = 0.5 * (FX[0] + FX[-1])
f = np.interp(xr, np.concatenate([[-Ib], xc, [Sb]]), np.concatenate([[fe], FX, [fe]]))        # gemiddelde windfactor op de echte bedden, per vak
fp = factor_bed(np.tile(hr, 8))[3 * n1:4 * n1]                                                   # ter vergelijking: op het gemiddelde profiel
print(f"windfactor: dal (bovenwinds) {f[0]:.3f}, kam {f[np.argmin(abs(xr))]:.3f}, maximum {f.max():.3f} op {xr[np.argmax(f)]:+.1f} mm, minimum {f.min():.3f} op {xr[np.argmin(f)]:+.1f} mm")
ust, kap, z0, rho = 0.35, 0.4, 0.2e-3 / 30, 1.2
zk = z0 * np.exp(np.log(0.5 / z0) * np.arange(200) / 199)
WPS = [os.path.join(MAP, "c23_z271_WP.npz")] if RUN == "IB" else [os.path.join(MAP, f"c23_z{z}_{RUN}.npz") for z in ZADEN]
bron = T("logprofiel zonder korrels (proef)", "log profile without grains (trial)")
VEN = f"{T0 / 60:.0f}–{T1 / 60:.0f} min"
if all(os.path.exists(W_) and "tp" in np.load(W_).files for W_ in WPS):
    Us = []
    TPS = []
    for W_ in WPS:
        w = np.load(W_); tt = w["t"].astype(float); TPS += list(w["tp"][(tt > T0) & (tt <= T1)])
    for tpi in TPS:
        tm = 0.5 * (tpi[1:] + tpi[:-1]); tf = np.maximum(ust ** 2 - tm / rho, 1e-6 * ust ** 2); zm = np.sqrt(zk[1:] * zk[:-1])
        Us.append(np.concatenate([[0.0], np.cumsum(np.sqrt(tf) / (kap * zm) * np.diff(zk))]))
    Uk = np.mean(Us, 0); bron = T(f"domeinprofiel met terugwerking van de korrels ({VEN})", f"domain profile with grain feedback ({VEN})")
else:
    Uk = ust / kap * np.log(zk / z0)
def U(zr_mm):
    zr = np.asarray(zr_mm) * 1e-3; return np.where(zr <= z0, 0.0, np.interp(np.log(np.maximum(zr, z0)), np.log(zk), Uk))
U0 = ust / kap * np.log(np.array([1e-3, 5e-3, 20e-3]) / z0)
print("U(z) mm 1/5/20:", np.round(U([1, 5, 20]), 2), "zonder korrels", np.round(U0, 2), "| bron:", bron)
if os.environ.get("MECH_GEENFIG") == "1":   # 13 dec.: alleen getallen voor de animatie (maak_animatie_mechanisme.py), geen figuur
    np.savez(os.path.join(os.environ.get("OUT", "."), f"mechanisme_{UIT or 'verzadigd'}.npz"), xc=xc, zc=zc, Ib=Ib, Sb=Sb, Hb=Hb, n=len(Hr), rate=rate, ej=ej, vv=vv, al=al, xr=xr, f=f, Uk=Uk, zk=zk, IB=IB, RR=np.array(RR))
    print("alleen npz"); sys.exit(0)

# ---------- figuur (handmatige opmaak: één schaal in mm voor alle profielpanelen) ----------
XL = (-Ib - 3, Sb + 3); SCH = 12.0 / (XL[1] - XL[0])                         # inch per mm
ZT = 40; HA = (ZT + 9) * SCH; HB = 17 * SCH; HF = 1.25; HG = 1.6; LM, W_ = 1.0, 12.0
blokken = [("a", HA), ("w", HF), ("b", HB), ("c", HB), ("d", HB), ("e", HB), ("f", HG), ("g", HG)]
gap = 0.62; FH = sum(h for _, h in blokken) + gap * len(blokken) + 0.6; fig = plt.figure(figsize=(LM + W_ + 1.3, FH)); AX = {}; y = FH - 0.6
for nm, h in blokken:
    y -= gap + h; AX[nm] = fig.add_axes([LM / (LM + W_ + 1.3), y / FH, W_ / (LM + W_ + 1.3), h / FH])
def bed(ax, ylo, ytop):
    ax.fill_between(X, ylo, Z, color="#e8d9b5", zorder=2); ax.plot(X, Z, color="#7a6232", lw=1.4, zorder=3)
    ax.set_xlim(*XL); ax.set_ylim(ylo, ytop); ax.axvline(0, color="0.6", lw=0.7, ls=":", zorder=1); ax.set_ylabel(T("hoogte (mm)", "height (mm)"))
# (a) wind
ax = AX["a"]; zrel = np.linspace(0, ZT, 201); XX, ZR = np.meshgrid(xr, zrel); uu = U(ZR) * f[None, :]; ZA = ZR + hr[None, :]
pc = ax.pcolormesh(XX, ZA, uu, cmap="Blues", shading="auto", vmin=0, vmax=VMAX if VMAX > 0 else np.nanmax(uu), zorder=0)
cs = ax.contour(XX, ZA, uu, levels=np.arange(1, 13), colors="#1f3d66", linewidths=0.6, zorder=1); ax.clabel(cs, fmt="%d m/s", fontsize=7)
for zr_ in (1, 3, 6, 12, 20, 30):
    xa = np.arange(-Ib + 4, Sb - 2, 9.0); fa = np.interp(xa, xr, f); ha = np.interp(xa, xr, hr); ua = U(zr_) * fa
    ax.quiver(xa, ha + zr_, ua, 0 * ua, angles="xy", scale_units="xy", scale=1 / 0.9, width=0.0016, headwidth=4, color="k", zorder=4)
bed(ax, -3, ZT + 6)
ax.set_title(T(f"(a) wind zoals het model hem oplegt: overal langs de x-as (geen verticale component); het hele profiel volgt het bed en schaalt met de windfactor in (b).\n"
             f"Pijlen op 1, 3, 6, 12, 20, 30 mm boven het plaatselijke bed, lengte 0.9 mm per m/s. Profiel U(z): {bron}.",
             f"(a) wind as imposed in the model: everywhere along the x-axis (no vertical component); the whole profile follows the bed and scales with the wind factor in (b).\n"
             f"Arrows at 1, 3, 6, 12, 20, 30 mm above the local bed, length 0.9 mm per m/s. Profile U(z): {bron}."), fontsize=9.5, loc="left")
ax.annotate("", xy=(XL[0] + 22, ZT + 3), xytext=(XL[0] + 4, ZT + 3), arrowprops=dict(arrowstyle="->", lw=1.6)); ax.text(XL[0] + 24, ZT + 2.2, "wind", fontsize=9)
cax = fig.add_axes([(LM + W_ + 0.15) / (LM + W_ + 1.3), AX["a"].get_position().y0, 0.12 / (LM + W_ + 1.3), AX["a"].get_position().height])
cb = fig.colorbar(pc, cax=cax); cb.set_label(T("windsnelheid (m/s)", "wind speed (m/s)"), fontsize=8)
# (b) windfactor
ax = AX["w"]; ax.plot(xr, f, color="#1f5fa8", lw=1.8, label=T("gemiddelde over de echte bedden (wat de korrels voelen; gebruikt in (a))", "mean over the actual beds (what the grains experience; used in (a))")); ax.plot(xr, fp, color="#1f5fa8", lw=0.9, ls="--", label=T("op het gemiddelde profiel", "on the mean profile")); ax.legend(fontsize=8, loc="lower left"); ax.axhline(1, color="0.6", lw=0.8); ax.axvline(0, color="0.6", lw=0.7, ls=":"); ax.set_xlim(*XL)
ax.set_ylabel(T("windfactor", "wind factor")); ax.set_ylim(0, 1.7)
ax.set_title(T(f"(b) windfactor √(1 + τ′/τ₀) (A, B uit de theorie voor ruw bed, z₀ 0.1 mm; met plafond): bovenwinds dal {f[0]:.2f}, "
             f"kam {f[np.argmin(abs(xr))]:.2f}, maximum {f.max():.2f} op {xr[np.argmax(f)]:+.0f} mm, minimum {f.min():.2f} op {xr[np.argmin(f)]:+.0f} mm",
             f"(b) wind factor √(1 + τ′/τ₀) (A, B from rough-bed theory, z₀ 0.1 mm; with ceiling): upwind trough {f[0]:.2f}, "
             f"crest {f[np.argmin(abs(xr))]:.2f}, maximum {f.max():.2f} at {xr[np.argmax(f)]:+.0f} mm, minimum {f.min():.2f} at {xr[np.argmin(f)]:+.0f} mm"), fontsize=9.5, loc="left")
# (c-f) neerdalende korrels per baanklasse
SC = 4.0                                                                      # mm per m/s
rmax = np.nanmax(rate)
for c, nm in enumerate("bcde"):
    ax = AX[nm]; bed(ax, -2, 15)
    for j in range(c % 2, len(xc), 2):
        if IB[j, c, 0] < 50: continue
        L_ = vv[j, c] * SC * (5 if c == 0 else 1); a_ = al[j, c]
        ax.quiver(xc[j], zc[j], L_ * np.cos(a_), -L_ * np.sin(a_), angles="xy", scale_units="xy", scale=1, pivot="tip", color=KKL[c],
                  width=0.0008 + 0.0042 * rate[j, c] / rmax, headwidth=3.2, headlength=4, headaxislength=3.6, zorder=4)
    n_ = IB[:, c, 0].sum(); aand = n_ / IB[:, :, 0].sum(); lt = "cdef"[c]
    vgem, hgem, egem = IB[:, c, 1].sum() / n_, np.degrees(IB[:, c, 2].sum() / n_), IB[:, c, 5].sum() / n_
    if EN:
        tit = (f"({lt}) impacting grains from hops with apex {KLAS[c]} above the bed: {aand:.0%} of impacts, mean {vgem:.2f} m/s, "
               f"descent angle {hgem:.0f}°, {egem:.2f} ejected per impact" + (" (arrows drawn 5 × longer)" if c == 0 else "")
               + ("\narrows (c–f): direction = mean descent angle relative to the x-axis, length 4 mm per m/s impact speed, width by impacts per mm per min; "
                  "tip = impact position; every other bin drawn" if c == 0 else ""))
    else:
        tit = (f"({lt}) inslaande korrels uit sprongen met hoogste punt {KLAS[c]} boven het bed: {aand:.0%} van de inslagen, gemiddeld {vgem:.2f} m/s, "
               f"daalhoek {hgem:.0f}°, {egem:.2f} weggeslagen per inslag" + (" (pijlen 5 x langer getekend)" if c == 0 else "")
               + ("\npijlen (c–f): richting = gemiddelde daalhoek t.o.v. de x-as, lengte 4 mm per m/s inslagsnelheid, dikte naar het aantal inslagen per mm per min; "
                  "punt = plaats van de inslag; om het andere vak getekend" if c == 0 else ""))
    ax.set_title(tit, fontsize=9, loc="left")
# (g) inslagen per mm per min langs de ribbel
ax = AX["f"]; bot = np.zeros(len(xc))
for c in range(4):
    ax.fill_between(xc, bot, bot + rate[:, c], color=KKL[c], alpha=0.85, label=T(f"sprongen {KLAS[c]}", f"hops {KLAS[c]}"), step="mid"); bot = bot + rate[:, c]
ax.set_xlim(*XL); ax.set_ylabel(T("inslagen\nper mm per min", "impacts\nper mm per min")); ax.axvline(0, color="0.5", lw=0.7, ls=":"); ax.legend(fontsize=8, ncol=4, loc="upper left")
ax.set_title(T("(g) waar de korrels inslaan: aantal per mm bed per minuut, opgestapeld naar sprongklasse", "(g) where grains impact: number per mm of bed per minute, stacked by hop class"), fontsize=9.5, loc="left")
# (h) weggeslagen korrels per mm per min langs de ribbel
ax = AX["g"]; bot = np.zeros(len(xc))
for c in range(4):
    e_ = rate[:, c] * ej[:, c]; ax.fill_between(xc, bot, bot + e_, color=KKL[c], alpha=0.85, step="mid"); bot = bot + e_
ax2 = ax.twinx(); ax2.plot(xc, IB[:, :, 5].sum(1) / IB[:, :, 0].sum(1), color="k", lw=1.5, label=T("weggeslagen per inslag (rechts)", "ejected per impact (right)")); ax2.set_ylabel(T("per inslag", "per impact")); ax2.legend(fontsize=8, loc="upper right")
ax.set_xlim(*XL); ax.set_ylabel(T("weggeslagen\nper mm per min", "ejected\nper mm per min")); ax.axvline(0, color="0.5", lw=0.7, ls=":")
ax.set_xlabel(T("afstand tot de kam (mm); links het bovenwindse dal, rechts het benedenwindse dal", "distance from the crest (mm); upwind trough on the left, downwind trough on the right"))
ax.set_title(T("(h) waar korrels worden weggeslagen: aantal per mm bed per minuut, naar de sprongklasse van de inslaande korrel", "(h) where grains are ejected: number per mm of bed per minute, by hop class of the impacting grain"), fontsize=9.5, loc="left")
KOP_NL = os.environ.get("MECH_KOP", f"Wind en neerdalende korrels boven de gemiddelde verzadigde ribbel (minimaal model, {VEN}, 4 zaden; profielpanelen op ware schaal)")
KOP_EN = os.environ.get("MECH_KOP_EN", f"Wind and descending grains over the mean mature ripple (minimal model, {VEN}, 4 seeds; profile panels at true scale)")
SUF_NL = f"; ribbeldrempels x {np.mean(RR):.2f} (meegeschaald met het reliëf)" if SCHAAL else ""; SUF_EN = f"; ripple thresholds × {np.mean(RR):.2f} (scaled with relief)" if SCHAAL else ""
fig.text(0.5, 1 - 0.25 / FH, T(f"{KOP_NL}\n"
         f"ribbellengte L (kam tot kam) {L:.0f} mm, ribbelhoogte H (kam tot benedenwinds dal) {Hb:.1f} mm, loef I {Ib:.0f} mm, lij S {Sb:.0f} mm{SUF_NL}",
         f"{KOP_EN}\n"
         f"crest spacing L {L:.0f} mm, height H (crest to downwind trough) {Hb:.1f} mm, stoss length I {Ib:.0f} mm, lee length S {Sb:.0f} mm{SUF_EN}"), fontsize=12, linespacing=1.4, ha="center", va="top")
np.savez(os.path.join(os.environ.get("OUT", "."), f"mechanisme_{UIT or 'verzadigd'}.npz"), xc=xc, zc=zc, Ib=Ib, Sb=Sb, Hb=Hb, n=len(Hr), rate=rate, ej=ej, vv=vv, al=al, xr=xr, f=f, Uk=Uk, zk=zk, IB=IB, RR=np.array(RR))
plt.savefig(os.path.join(HIER, (UIT and f"figuur_mechanisme_{UIT}") or "figuur_mechanisme") + ("_en.png" if EN else ".png"), dpi=140, bbox_inches="tight"); print("klaar")
