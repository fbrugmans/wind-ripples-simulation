"""PROCESANALYSE DEEL 2: ZONDER SALTATIE (vastgelegd 2 dec. 2026, LEESMIJ; gedachte-experiment, BESCHRIJVEND, geen toets).
Runs in ontwikkel/zondersalt (patch_zondersalt.py), alle SALTATIE=0 (geen korrels in de lucht: geen inslagen, kruipen, wegslaan; alleen voortglijden
door de wind en vallen bij de rusthoek), zaden 271-274, 4 uur, vanaf vlak bed met ruis (zoals _OAL):
  _ZS1  u*_b 0.208 (als nu, Owen), z0 0.1 mm (als nu)            = alleen de saltatie uit
  _ZS2  u*_b 0.35 (volle wind, geen afremming), z0 0.1 mm
  _ZS3  u*_b 0.208, z0 0.007 mm (stilliggend zand, ~d/30)
  _ZS4  u*_b 0.35, z0 0.007 mm                                     = fysisch meest samenhangend
  _ZS5  als _ZS4, voortglijden met de kruipregel (GLIJ_KRUIP=1: toevallige afstand, l = 21 mm x f^2)
Referentie _OAL (hoofdmap, met saltatie).
Vooraf vastgelegde definitie 'patroon': rms van het bed >= 0.5 mm EN een piek in het spectrum: het maximum van het gemiddelde vermogensspectrum
(golflengte 10-500 mm, 5 bakken gladgestreken) ligt binnen het bereik (niet in de drie langste bakken 305 / 357 / 428 mm, domein 2140 mm)
en is >= 5 x de mediaan van dat bereik. Toets van de definitie (2 dec.): sinus 100 mm + ruis ja; witte ruis nee; toevalswandeling nee.
Daarnaast: golflengte van de piek, ribbelmaten zoals elders (prominentie 3 mm, H >= 2.5: L, H, SI, SIr, tan i, tan s, Sk), migratie v (mm/min),
aandeel voortglijden niet (geen andere transportvorm). Migratie naast literatuur: veld 1-18, windtunnel 16-36 mm/min (CLAUDE.md), 1983 ~5 mm/min.
Tijdreeks rms en piekgolflengte op 1, 5, 15, 30, 60, 120, 240 min (zaad 271-274 gemiddeld).
Gebruik:  python3 analyse_zondersalt.py
"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
OM = os.environ.get("RUNS", ".")   # release 1.3: all runs in one folder
sys.argv = sys.argv[:1]


def laad(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HIER, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


RE = laad("analyse_robuust_e"); AF = RE.AF; ALLE = (271, 272, 273, 274)
REEKS = [("OAL", "met saltatie (minimaal model)", OM), ("ZS1", "zonder; u*b 0.208, z0 0.1", OM), ("ZS2", "zonder; u*b 0.35,  z0 0.1", OM),
         ("ZS3", "zonder; u*b 0.208, z0 0.007", OM), ("ZS4", "zonder; u*b 0.35,  z0 0.007", OM), ("ZS5", "ZS4 + kruipregel", OM)]
VENSTER = (12600, 14400, "210-240 min")
MATEN = ("n", "L", "H", "SI", "SIr", "tani", "tans", "Sk", "v")
TIJDEN = (60, 300, 900, 1800, 3600, 7200, 14400)


def spectrum(h, dx_mm):
    """gemiddeld vermogensspectrum over de rijen h (mm), golflengte in mm."""
    h = h - h.mean(axis=1, keepdims=True)
    P = (np.abs(np.fft.rfft(h, axis=1)) ** 2).mean(axis=0)
    k = np.fft.rfftfreq(h.shape[1], d=dx_mm)
    lam = np.full_like(k, np.inf); lam[1:] = 1 / k[1:]
    return lam, P


def patroon(h, dx_mm):
    """rms (mm), piekgolflengte (mm), piek/mediaan, patroon ja/nee volgens de vooraf vastgelegde definitie."""
    rms = float(np.mean(h.std(axis=1)))
    lam, P = spectrum(h, dx_mm)
    s = (lam >= 10) & (lam <= 500)
    l_, p_ = lam[s][::-1], P[s][::-1]                      # oplopende golflengte
    p_ = np.convolve(p_, np.ones(5) / 5, "same")
    i = int(np.argmax(p_)); rel = p_[i] / np.median(p_)
    binnen = 0 < i < len(p_) - 3
    return rms, float(l_[i]), float(rel), bool(rms >= 0.5 and binnen and rel >= 5)


def bed(map_, naam, z, t0, t1):
    a = np.load(os.path.join(map_, f"c23_z{z}_{naam}.npz")); t = a["t"]; s = (t > t0 - 1e-9) & (t <= t1 + 1e-9)
    dz, dx = float(a["dz"]), float(a["dx"])   # in de runbestanden in mm (0.2 / 0.4)
    if dx < 0.01: dz, dx = dz * 1e3, dx * 1e3
    return a["h"][s].astype(float) * dz, dx


def zaden(map_, naam):
    return [z for z in ALLE if os.path.exists(os.path.join(map_, f"c23_z{z}_{naam}.npz"))
            and float(np.load(os.path.join(map_, f"c23_z{z}_{naam}.npz"))["t"][-1]) >= VENSTER[1] - 1e-9]


def ribbels(map_, naam, zs):
    t0, t1 = VENSTER[:2]
    RE.T0, RE.T1, AF.T0, AF.T1 = t0, t1, t0, t1
    AF.ZADEN = zs; RE.ZADEN = zs
    try:
        P = AF.per_zaad(map_, naam); sk, _ = RE.sk_per_zaad(map_, naam)
    except Exception as e:
        print(f"    (ribbelmaten {naam}: {type(e).__name__}: {e})"); return {}
    if P is None: return {}
    return {z: dict({k: P[z].get(k, np.nan) for k in MATEN if k != "Sk"}, Sk=sk.get(z, np.nan) if hasattr(sk, "get") else np.nan) for z in zs}


def f(x, fm):
    return "   -" if x is None or not np.isfinite(x) else fm.format(x)


if __name__ == "__main__":
    print(__doc__.split("Gebruik")[0])
    print(f"Venster {VENSTER[2]}. Patroon (per zaad): rms / piekgolflengte / piek:mediaan / ja-nee.")
    for naam, oms, m in REEKS:
        zs = zaden(m, naam)
        if not zs: print(f"  {naam:4s} {oms:30s} ontbreekt / te kort"); continue
        rij = []
        for z in zs:
            h, dx = bed(m, naam, z, *VENSTER[:2]); rij.append(patroon(h, dx))
        print(f"  {naam:4s} {oms:30s} " + "  ".join(f"z{z} {r[0]:.2f}/{r[1]:.0f}/{r[2]:.0f}/{'ja' if r[3] else 'nee'}" for z, r in zip(zs, rij))
              + f"   patroon {sum(r[3] for r in rij)}/{len(rij)}")
    print("\nRibbelmaten (gemiddelde over de zaden; prominentie 3 mm, H >= 2.5; leeg = geen ribbels gevonden). Veld 1983: L 107, H 5.1, SI 3.0, SIr 3.17, tan i 0.064, tan s 0.20, v ~5.")
    print(f"  {'reeks':4s} {'':30s} {'zaden':>5s} " + " ".join(f"{k:>6s}" for k in MATEN))
    for naam, oms, m in REEKS:
        zs = zaden(m, naam)
        if not zs: continue
        R = ribbels(m, naam, zs)
        if not R: print(f"  {naam:4s} {oms:30s} {len(zs):5d}   geen ribbelmaten"); continue
        g = {k: np.nanmean([R[z][k] for z in R]) if any(np.isfinite(R[z][k]) for z in R) else np.nan for k in MATEN}
        print(f"  {naam:4s} {oms:30s} {len(zs):5d} " + " ".join(f(g[k], "{:6.3f}" if k in ("tani", "tans") else "{:6.2f}") for k in MATEN))
    print("\nTijdreeks (gemiddeld over de zaden): rms (mm) / piekgolflengte (mm)")
    print(f"  {'reeks':4s} " + " ".join(f"{t // 60:>12d}m" for t in TIJDEN))
    for naam, oms, m in REEKS:
        zs = [z for z in ALLE if os.path.exists(os.path.join(m, f"c23_z{z}_{naam}.npz"))]
        if not zs: continue
        uit = []
        for t in TIJDEN:
            r = []
            for z in zs:
                h, dx = bed(m, naam, z, t - 30, t)
                if len(h): r.append(patroon(h[-1:], dx))
            uit.append(f"{np.mean([x[0] for x in r]):5.2f}/{np.median([x[1] for x in r]):5.0f}" if r else "     -")
        print(f"  {naam:4s} " + " ".join(f"{u:>13s}" for u in uit))
