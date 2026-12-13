"""HOOGTEBALANS PER PROCES (vraag Brugmans 13 dec. 2026: verzadigde ribbelhoogte tegen alle transportprocessen; achteraf, beschrijvend, geen nieuwe runs; LEESMIJ 13 dec.).
Runs: de maatgrensruns (startscripts/maatgrens.sh; _OAL met teller GPKOL, opname 30 s, 2 uur, zaden 271-274):
_MGV vlak bed (reliëf groeit van onder), _MG143 sinus 143 mm hoogte 6 mm en _MGH sinus 143 mm hoogte 12 mm (beginnen boven de eindtoestand), _MG69 en _MG268 ter vergelijking.
Per interval van 30 s en proces (kruipen, voortglijden, lawine, landen, wegslaan; GPKOL ctx 1-5, 'overig' is 0) in de hoofdband 100-200 mm:
  sigma_p = sum_k Re(P_k conj(Hm_k)) / sum_k |Hm_k|^2 / dt   (per uur; Hm = gemiddelde van het bed aan begin en eind van het interval)
  = relatieve groei van het reliëf in die band door proces p; verschuiven zonder vormverandering geeft 0 (migratie valt weg); som over de processen = d ln(rms)/dt.
  rms = reliëf in de band (mm) halverwege het interval. Het interval waarin de sinus is opgelegd telt mee (bed aan het begin = bed na het opleggen).
Uitvoer: tabel per reeks en tijdvenster (gemiddelde over intervallen en zaden) -> startscripts/hoogtebalans.txt; alle intervallen -> startscripts/hoogtebalans.npz.
Gebruik: python3 analyse_hoogtebalans.py <map met runs>
"""
import os, sys
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
ZADEN = (271, 272, 273, 274)
REEKSEN = [("MGV", "vlak bed"), ("MG143", "sinus 143 mm x 6 mm"), ("MGH", "sinus 143 mm x 12 mm"), ("MG69", "sinus 69 mm x 6 mm"), ("MG268", "sinus 268 mm x 6 mm")]
PROC = ["kruipen", "glijden", "lawine", "landen", "wegslaan"]
BAND = (100.0, 200.0)
VENSTERS = [(0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120)]


def een(f):
    q = np.load(f); dx, dz = float(q["dx"]), float(q["dz"]); t = q["t"].astype(float); tt = np.concatenate([[0.0], t])
    H = np.concatenate([q["h0"][None], q["h"]]).astype(np.int64) * dz; G = q["gp"].astype(np.int64)
    P = (G[:, 1::2, :] - G[:, 0::2, :])[:, 1:, :] * dz                # (interval, 5, N) mm
    N = H.shape[1]; lam = N * dx / np.arange(1, N // 2 + 1); kb = (lam >= BAND[0]) & (lam < BAND[1])
    F = np.fft.rfft(H - H.mean(1, keepdims=True), axis=1)[:, 1:N // 2 + 1][:, kb]
    FP = np.fft.rfft(P, axis=2)[:, :, 1:N // 2 + 1][:, :, kb]
    sp, Fs = None, 0
    if "sin_t" in q.files:
        sp = int(np.where(t >= float(q["sin_t"]) + 1e-9)[0][0])
        S = (q["sin_na"].astype(float) - q["sin_voor"].astype(float)) * dz; Fs = np.fft.rfft(S - S.mean())[1:N // 2 + 1][kb]
    rij = []
    for i in range(len(t)):
        if tt[i] < 60 and i != sp: continue                             # eerste minuut: inloop van de saltatie (behalve het sinusinterval)
        F0 = F[i] + (Fs if i == sp else 0); Hm = 0.5 * (F0 + F[i + 1]); n2 = (np.abs(Hm) ** 2).sum(); dth = (tt[i + 1] - tt[i]) / 3600
        sig = (FP[i] * np.conj(Hm)[None]).real.sum(1) / n2 / dth
        rij.append((0.5 * (tt[i] + tt[i + 1]) / 60, np.sqrt(2 * n2) / N, *sig))
    return np.array(rij)


def main():
    alles, regels = {}, ["HOOGTEBALANS PER PROCES (analyse_hoogtebalans.py; maatgrensruns, hoofdband 100-200 mm; beschrijvend)",
                         "relatieve groei van het reliëf in de band per proces (per uur); som = totaal = d ln(rms)/dt; rms in mm; gemiddelde over intervallen en 4 zaden",
                         f"  {'venster':>11s} {'rms':>5s} " + " ".join(f"{p:>9s}" for p in PROC) + f" {'land+wegsl':>10s} {'totaal':>8s}"]
    for r, oms in REEKSEN:
        V = [een(os.path.join(MAP, f"c23_z{z}_{r}.npz")) for z in ZADEN]; alles[r] = V
        regels.append(f"== _{r} ({oms})")
        for a, b in VENSTERS:
            rows = [v[(v[:, 0] > a) & (v[:, 0] <= b)] for v in V]; rows = [x for x in rows if len(x)]
            if not rows: continue
            m = np.concatenate(rows)[:, 1:].mean(0)
            regels.append(f"  {a:4.1f}-{b:5.1f} min {m[0]:5.2f} " + " ".join(f"{x:+9.1f}" for x in m[1:]) + f" {m[4] + m[5]:+10.1f} {m[1:].sum():+8.1f}")
    tekst = "\n".join(regels); print(tekst)
    with open(os.path.join(os.environ.get("OUT", "."), "hoogtebalans.txt"), "w") as fo: fo.write(tekst + "\n")
    np.savez_compressed(os.path.join(os.environ.get("OUT", "."), "hoogtebalans.npz"), proc=np.array(PROC),
                        **{f"{r}_{z}": v for r, V in alles.items() for z, v in zip(ZADEN, V)})


if __name__ == "__main__":
    main()
