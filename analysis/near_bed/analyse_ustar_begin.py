"""WINDSTERKTE EN HET BEGIN VAN DE RIBBELS IN _OAL (vastgelegd 11 dec. 2026, LEESMIJ; beschrijvend, geen criteria).
Reeksen _UB28/_UB35/_UB42/_UB50 (u* 0.28-0.50 m/s), vlak bed, 30 min, opname 5 s, zaden 271-274.
Per u*: (a) piek van f P van het over de zaden gemiddelde spectrum (glad_log b 0.04, 20-600 mm) en rms van het bed op vaste tijden;
(b) aandeel variantie in 20-50 / 50-100 / 100-200 / 200-600 mm; (c) t_vast = eerste tijd vanaf welke de piek binnen 10 % blijft van de gemiddelde piek 20-30 min;
(d) 'eerste zichtbare afstand' = piek bij de eerste opname met rms >= 0.4 mm (2 cellen); (e) dezelfde momenten uitgedrukt in opgetelde inslagen per mm bed
(maat voor de hoeveelheid transport sinds de start: toets van 'tijd boven de drempel').
Gebruik:  python3 analyse_ustar_begin.py <map met runs>
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("ps", os.path.join(HIER, "analyse_powerspectrum.py")); PS = importlib.util.module_from_spec(s); s.loader.exec_module(PS)
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
ZADEN = (271, 272, 273, 274); REEKSEN = [("UB28", 0.28), ("UB35", 0.35), ("UB42", 0.42), ("UB50", 0.50)]
VAST = [15, 30, 60, 120, 300, 600, 1200, 1800]; BANDEN = [(20, 50), (50, 100), (100, 200), (200, 600)]

def spec(h, dx):
    N = len(h); h = h - h.mean(); f = np.fft.rfftfreq(N, d=dx)[1:]; p = 2 * dx / N * np.abs(np.fft.rfft(h)[1:]) ** 2
    if N % 2 == 0: p[-1] /= 2
    return f, p

def piek(f, p):
    g = PS.glad_log(f, p); lam = 1 / f; k = (lam >= 20) & (lam <= 600); return lam[np.where(k)[0][np.argmax((f * g)[k])]]

print("Windsterkte en het begin van de ribbels, minimaal model _OAL, vlak bed, zaden", ZADEN, "- beschrijvend (LEESMIJ 11 dec.).")
print("piek = golflengte met de meeste variantie (f P, gemiddeld spectrum); inslagen/mm = opgeteld aantal inslagen per mm bed sinds de start.\n")
for r, u in REEKSEN:
    D = [np.load(os.path.join(MAP, f"c23_z{z}_{r}.npz")) for z in ZADEN if os.path.exists(os.path.join(MAP, f"c23_z{z}_{r}.npz"))]
    if not D: print(f"_{r}: geen runs\n"); continue
    dx, dz = float(D[0]["dx"]), float(D[0]["dz"]); t = D[0]["t"]; L = D[0]["h"].shape[1] * dx
    cum = np.mean([np.cumsum(d["ins"].sum(1)) / L for d in D], 0)
    pk = []; rms = []; aand = []
    for i in range(len(t)):
        P = []; R = []
        for d in D:
            h = d["h"][i] * dz; f, p = spec(h.astype(float), dx); P.append(p); R.append(h.std())
        P = np.mean(P, 0); pk.append(piek(f, P)); rms.append(np.mean(R)); lam = 1 / f; tot = P.sum()
        aand.append([P[(lam >= a) & (lam < b)].sum() / tot for a, b in BANDEN])
    pk, rms = np.array(pk), np.array(rms)
    eind = pk[(t > 1200) & (t <= 1800)].mean(); buiten = np.where(np.abs(pk / eind - 1) > 0.10)[0]
    iv = buiten[-1] + 1 if len(buiten) else 0; iz = np.argmax(rms >= 0.4) if np.any(rms >= 0.4) else None
    print(f"_{r}: u* {u:.2f} m/s, {len(D)} zaden, inslagen per mm per min (gem. 20-30 min) {np.diff(cum)[t[1:] > 1200].mean() * 60 / (t[1] - t[0]):.0f}")
    print(f"  {'t (min)':>7s} {'piek mm':>7s} {'rms mm':>6s} {'inslagen/mm':>11s}   % in " + " / ".join(f"{a}-{b}" for a, b in BANDEN))
    for tv in VAST:
        i = np.where(np.abs(t - tv) < 1e-6)[0]
        if len(i): i = i[0]; print(f"  {tv / 60:7.2f} {pk[i]:7.0f} {rms[i]:6.2f} {cum[i]:11.0f}   " + " / ".join(f"{100 * a:4.1f}" for a in aand[i]))
    print(f"  piek 20-30 min {eind:.0f} mm; t_vast {t[iv] / 60:.2f} min ({cum[iv]:.0f} inslagen/mm)" if iv < len(t) else "  piek niet vast")
    print(f"  eerste zichtbare afstand (rms >= 0.4 mm): " + (f"{pk[iz]:.0f} mm na {t[iz] / 60:.2f} min ({cum[iz]:.0f} inslagen/mm)" if iz is not None else "rms bereikt 0.4 mm niet") + "\n")
