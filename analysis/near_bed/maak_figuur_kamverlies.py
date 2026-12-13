"""12 dec. 2026 (vraag Michiel/Brugmans), herzien 13 dec. (herlezing, LEESMIJ 13 dec.): waarom verliest de kam hoogte?
(a) windfactor over sinusribbels van 3, 6 en 12 mm zoals het minimale model _OAL hem oplegt (ruw-bedtheorie, MOD_AB=1, MOD_Z0 0.1 mm, A/B als in run_fetch.py,
    filter 2 mm; zonder plafond), naast de windfactor op de gemiddelde volgroeide modelribbel (60-70 min, gemiddeld over de echte bedden, uit maak_figuur_mechanisme.py).
(b) windprofiel met terugwerking van de korrels (uitleesrun _WP, 60-70 min) boven kam en dalen van de gemiddelde modelribbel; zonder korrels ter vergelijking.
(c) kam tegen dal per hoogteklasse uit de kambaanproef (startscripts/kambaan.txt, opnamen van 5 s, 60-70 min): verhouding van de inslagen en van de weggeslagen korrels per inslag,
    met en zonder versnelling op de banen (_IB, _IBZ). De oude telling per 30 s (analyse_kamverlies.py) smeert de kam uit (startscripts/toetsen/kamverlies_uitsmeer.py).
Vraagt startscripts/mechanisme_verzadigd.npz (python3 figuren/maak_figuur_mechanisme.py <ontwikkel/kambaan>). TAAL=en: Engelse versie."""
import os, re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HIER = os.path.dirname(os.path.abspath(__file__)); ST = os.environ.get("OUT", ".")   # release 1.3.2: intermediate files in OUT
EN = os.environ.get("TAAL", "nl") == "en"
def T(nl, en): return en if EN else nl
_FA = (1.0702, 0.093069, 0.10838, 0.024835, 0.041603, 0.0010625); _FB = (0.036989, 0.15765, 0.11518, 0.0020249, 0.0028725, 0.00053483)
def ab_fit(e):
    R = np.log(2 * np.pi / e); a, b = _FA, _FB
    return 2 + (a[0] + a[1]*R + a[2]*R**2 + a[3]*R**3) / (1 + a[4]*R**2 + a[5]*R**4), (b[0] + b[1]*R + b[2]*R**2 + b[3]*R**3) / (1 + b[4]*R**2 + b[5]*R**4)
dx = 0.4e-3; L = 143e-3; N = int(round(4 * L / dx)); x = np.arange(N) * dx
k = 2 * np.pi * np.fft.rfftfreq(N, d=dx); kk = np.abs(k); Af, Bf = ab_fit(np.where(kk > 0, kk * 1e-4, 1.0))
kern = np.where(kk > 0, Af * kk + 1j * Bf * k, 0); filt = np.exp(-0.5 * (k * 2e-3) ** 2)
def factor(h): d = np.fft.irfft(kern * filt * np.fft.rfft(h - h.mean()), n=N); return np.sqrt(np.maximum(1 + d, 0))
kleur = {3: "#9ecae1", 6: "#4a86c5", 12: "#9e9e9e"}
fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1.05]))
# (a)
m = (x >= L) & (x < 2.5 * L); xs = (x[m] - 1.5 * L) * 1e3
for H in (3, 6, 12):
    h = 0.5 * H * 1e-3 * np.cos(2 * np.pi * (x - 1.5 * L) / L); f = factor(h)
    ax[0].plot(xs, f[m], color=kleur[H], lw=1.6, ls="-" if H < 12 else ":", label=T(f"sinus, kam–dal {H} mm", f"sinusoid, crest–trough {H} mm"))
    i = np.argmax(f[m]); print(f"sinus {H:2d} mm: kam {f[np.argmin(abs(x - 1.5 * L))]:.3f}, maximum {f[m][i]:.3f} op {xs[i]:+.0f} mm")
d = np.load(os.path.join(ST, "mechanisme_verzadigd.npz")); xr, fr = d["xr"], d["f"]; Hb = float(d["Hb"])
ax[0].plot(xr, fr, color="k", lw=2.4, label=T(f"gemiddelde modelribbel (H {Hb:.1f} mm, 60–70 min)", f"mean model ripple (H {Hb:.1f} mm, 60–70 min)"))
im = np.argmax(fr); ax[0].plot(xr[im], fr[im], "o", color="k", ms=6); ax[0].annotate(T(f"maximum {xr[im]:+.0f} mm", f"maximum {xr[im]:+.0f} mm"), (xr[im], fr[im]), xytext=(8, 4), textcoords="offset points", fontsize=8.5)
print(f"modelribbel: maximum {fr[im]:.3f} op {xr[im]:+.1f} mm, kam {fr[np.argmin(abs(xr))]:.3f}")
ax[0].axhline(1, color="0.6", lw=0.8); ax[0].axvline(0, color="0.6", lw=0.8, ls="--"); ax[0].set_xlim(-71.5, 71.5); ax[0].set_ylim(-0.05, 1.75)
ax[0].annotate("", xy=(68, 1.66), xytext=(38, 1.66), arrowprops=dict(arrowstyle="->", lw=1.5)); ax[0].text(41, 1.685, "wind", fontsize=9)
ax[0].set_xlabel(T("afstand tot de kam (mm)", "distance from the crest (mm)")); ax[0].set_ylabel(T("windfactor  √(1 + τ′/τ₀)", "wind factor  √(1 + τ′/τ₀)"))
ax[0].set_title(T("(a) windfactor: op een sinus ligt het maximum ~13 mm vóór de kam,\nop de spitse modelribbel ~1 mm (12 mm-sinus buiten de lineaire theorie)",
                  "(a) wind factor: on a sinusoid the maximum lies ~13 mm upwind of the crest,\non the sharp-crested model ripple ~1 mm (12 mm sinusoid beyond linear theory)"), fontsize=10)
ax[0].legend(fontsize=8.3, loc="lower center")
# (b)
Uk, zk = d["Uk"], d["zk"]; z = np.linspace(0.3, 30, 300)
def U(zm): return np.interp(np.log(zm * 1e-3), np.log(zk), Uk)
fk, fdo, flij = fr[np.argmin(abs(xr))], fr[0], fr.min()
u0 = 0.35 / 0.4 * np.log(z * 1e-3 / (0.2e-3 / 30))
ax[1].plot(U(z) * fk, z, color="k", lw=2.2, label=T(f"boven de kam (x {fk:.2f})", f"above the crest (× {fk:.2f})"))
ax[1].plot(U(z) * fdo, z, color="#4a86c5", lw=1.6, ls="--", label=T(f"boven het bovenwindse dal (x {fdo:.2f})", f"above the upwind trough (× {fdo:.2f})"))
ax[1].plot(U(z) * flij, z, color="#4a86c5", lw=1.2, ls=":", label=T(f"diepste windschaduw in de lij (x {flij:.2f})", f"deepest wind shadow on the lee (× {flij:.2f})"))
ax[1].plot(U(z), z, color="0.45", lw=1.2, label=T("vlak bed, met korrels", "level bed, with grains"))
ax[1].plot(u0, z, color="0.7", lw=1, ls="-.", label=T("vlak bed, zonder korrels (ter vergelijking)", "level bed, without grains (for comparison)"))
ax[1].set_ylim(0, 30); ax[1].set_xlim(0, 8); ax[1].set_xlabel(T("windsnelheid (m/s)", "wind speed (m/s)")); ax[1].set_ylabel(T("hoogte boven het plaatselijke bed (mm)", "height above the local bed (mm)"))
ax[1].set_title(T("(b) windprofiel met korrels (60–70 min): het hele profiel\nvolgt het bed en schaalt met de windfactor uit (a)",
                  "(b) wind profile with grains (60–70 min): the whole profile\nfollows the bed and scales with the wind factor from (a)"), fontsize=10); ax[1].legend(fontsize=8, loc="upper left")
# (c)
tekst = open(os.path.join(ST, "kambaan.txt")).read()
def lees(sectie):
    s = tekst.split(sectie, 1)[1].split("===", 1)[0]; uit = []
    for kop, blok in re.findall(r"\n    (H < 5|H 5-7|H >= 7) \((.*?)(?=\n    (?:H |alle)|\Z)", s, flags=re.S):
        n, hg = re.search(r"(\d+) ribbel-opnamen, H gem\. ([\d.]+)", blok).groups()
        ik, idl = map(float, re.search(r"inslagen per mm per min\s+kam\s+([\d.]+)\s+dal\s+([\d.]+)", blok).groups())
        ek, edl = map(float, re.search(r"ejecties uitgevoerd\s+kam\s+([\d.]+)\s+dal\s+([\d.]+)", blok).groups())
        uit.append((float(hg), int(n), ik / idl, ek / edl, ik * ek / (idl * edl)))
    return np.array(uit)
A, Z = lees("=== _IB:"), lees("=== _IBZ:")
for R_, nm in ((A, "_IB"), (Z, "_IBZ")): print(nm, np.round(R_, 3).tolist())
ax[2].axhline(1, color="0.6", lw=0.8)
ax[2].plot(A[:, 0], A[:, 2], "o-", color="#b5462b", lw=2, ms=7, label=T("inslagen per mm, kam / dal", "impacts per mm, crest / trough"))
ax[2].plot(A[:, 0], A[:, 3], "s-", color="#2b6cb5", lw=2, ms=6, label=T("weggeslagen per inslag, kam / dal", "ejected per impact, crest / trough"))
ax[2].plot(A[:, 0], A[:, 4], "^--", color="k", lw=1.2, ms=6, label=T("weggeslagen per mm = product", "ejected per mm = product"))
ax[2].plot(Z[:, 0], Z[:, 2], "o:", color="#b5462b", mfc="white", lw=1.2, ms=6, label=T("inslagen, zonder versnelling op de banen", "impacts, without speed-up on trajectories"))
ax[2].plot([5.1], [1.15], "x", color="0.4", ms=9, mew=2); ax[2].annotate(T("telling per 30 s (uitgesmeerd)", "counted per 30 s (smeared)"), (5.1, 1.15), xytext=(8, -4), textcoords="offset points", fontsize=8, color="0.35")
for (hg, n, *_r) in A:
    if n < 500: ax[2].annotate(f"n {int(n)}", (hg, _r[0]), xytext=(-12, 8), textcoords="offset points", fontsize=7.5, color="0.4")
ax[2].set_xlim(3.5, 11); ax[2].set_ylim(0.85, 2.65); ax[2].set_xlabel(T("ribbelhoogte H (mm; klassen < 5, 5–7, ≥ 7)", "ripple height H (mm; classes < 5, 5–7, ≥ 7)"))
ax[2].set_ylabel(T("verhouding kam / dal (zones ± 2 mm)", "ratio crest / trough (zones ± 2 mm)"))
ax[2].set_title(T("(c) de kam verliest vooral doordat hij vaker geraakt wordt:\n1,7–2,0 x zoveel inslagen, per inslag 3–7 % meer weggeslagen",
                  "(c) the crest loses mainly because it is hit more often:\n1.7–2.0 × as many impacts, 3–7% more ejected per impact"), fontsize=10)
ax[2].legend(fontsize=7.8, loc="center right", bbox_to_anchor=(1.0, 0.42))
fig.text(0.5, 0.01, T("Minimaal model, 4 zaden. (c): opnamen van 5 s, 60–70 min; n = aantal ribbelopnamen (klasse ≥ 7 mm klein). Zonder versnelling op de banen worden de ribbels hoger (H tot ~10 mm).",
                      "Minimal model, 4 seeds. (c): 5-s records, 60–70 min; n = number of ripple records (class ≥ 7 mm small). Without speed-up on trajectories the ripples grow higher (H up to ~10 mm)."),
         ha="center", fontsize=8.5, color="0.3")
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(os.path.join(HIER, "figuur_kamverlies" + ("_en" if EN else "") + ".png"), dpi=150)
