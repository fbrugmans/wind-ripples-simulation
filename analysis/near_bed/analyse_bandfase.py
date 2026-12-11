"""Ribbelprofiel uit de fasen van de brede harmonische bulten (19 nov. 2026, LEESMIJ; beschrijvend; vraag Brugmans).

Per opname: bandfilter G_j(f) = exp(-(f - j f0)^2 / (2 (j s)^2)) op j f0, analytisch signaal z_j = A_j e^{i phi_j} (alleen positieve f, x2).
Koppeling met de grondband: theta_j = phi_j - j phi_1; C_j = sum w e^{i theta_j} / sum w, w = A_1^j A_j. R_j = |C_j|, theta_j = arg C_j.
Reconstructie (alleen het gekoppelde deel): h(psi) = sum_j R_j <A_j> cos(j psi + theta_j); psi = phi_1, kam van band 1 op psi = 0, wind +psi.
Controle: ruw bed gemiddeld per bin van phi_1 (24 bins, gewogen met A_1). Nulpunt: ruis met hetzelfde spectrum, willekeurige fasen.
Gebruik:  python3 analyse_bandfase.py <map met SR0>      zelftoets:  python3 analyse_bandfase.py toets
"""
import os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
import numpy as np

F0 = 1 / 126.0; S = 0.46 * F0; J = 4; NB = 24; ZADEN = (271, 272, 273, 274)


def banden(h, dx):
    N = len(h); f = np.fft.rfftfreq(N, d=dx); F = np.fft.rfft(h - h.mean())
    Z = []
    for j in range(1, J + 1):
        G = np.exp(-(f - j * F0) ** 2 / (2 * (j * S) ** 2)); G[0] = 0
        full = np.zeros(N, complex); full[:len(f)] = 2 * F * G   # analytisch signaal: alleen positieve frequenties
        if N % 2 == 0: full[len(f) - 1] /= 2
        Z.append(np.fft.ifft(full))
    return Z


class Som:
    def __init__(s): s.C = np.zeros(J + 1, complex); s.W = np.zeros(J + 1); s.A = np.zeros(J + 1); s.nA = 0; s.bin_h = np.zeros(NB); s.bin_w = np.zeros(NB)

    def voeg(s, h, dx):
        Z = banden(h, dx); A = [np.abs(z) for z in Z]; ph = [np.angle(z) for z in Z]
        for j in range(1, J + 1):
            w = A[0] ** j * A[j - 1]; s.C[j] += np.sum(w * np.exp(1j * (ph[j - 1] - j * ph[0]))); s.W[j] += np.sum(w); s.A[j] += np.mean(A[j - 1])
        s.nA += 1
        b = ((ph[0] % (2 * np.pi)) / (2 * np.pi) * NB).astype(int) % NB
        s.bin_h += np.bincount(b, weights=A[0] * (h - h.mean()), minlength=NB); s.bin_w += np.bincount(b, weights=A[0], minlength=NB)

    def uit(s):
        C = s.C[1:] / s.W[1:]; R = np.abs(C); th = np.angle(C); Am = s.A[1:] / s.nA
        psi = np.linspace(0, 2 * np.pi, 512, endpoint=False)
        hr = sum(R[j - 1] * Am[j - 1] * np.cos(j * psi + th[j - 1]) for j in range(1, J + 1))
        hb = s.bin_h / np.maximum(s.bin_w, 1e-12); pb = (np.arange(NB) + 0.5) / NB * 2 * np.pi
        return dict(R=R, th=np.degrees(th), Am=Am, psi=psi, hr=hr, pb=pb, hb=hb)


def vormmaten(psi, h):
    it, idl = int(np.argmax(h)), int(np.argmin(h)); L = 2 * np.pi; Sx = (psi[idl] - psi[it]) % L; I = L - Sx
    hh = np.concatenate([h, h[:1]]); pp = np.concatenate([psi, [L]]); s = np.gradient(hh, pp)[:-1]
    return dict(SI=I / Sx if Sx > 0 else np.nan, Sk=-np.mean(s ** 3) / np.mean(s ** 2) ** 1.5, H=float(np.ptp(h)))


def surrogaat(h, rng):
    F = np.fft.rfft(h - h.mean()); ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
    if len(h) % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(h))


def toets():
    rng = np.random.default_rng(5); dx = 0.4; N = 5350
    for q, lab in ((0.75, "scheef (SI 3)"), (0.5, "symmetrisch (SI 1)")):
        som = Som()
        for r in range(10):
            x = []; pos = 0.0
            while pos < N * dx: lam = max(40, rng.normal(126, 35)); x.append((pos, lam)); pos += lam
            xx = np.arange(N) * dx; h = np.zeros(N)
            for p0, lam in x:
                m = (xx >= p0) & (xx < p0 + lam); u = (xx[m] - p0) / lam; h[m] = 2.5 * np.where(u < q, u / q, (1 - u) / (1 - q))
            som.voeg(h + 0.3 * rng.standard_normal(N), dx)
        o = som.uit(); mr = vormmaten(o["psi"], o["hr"]); mb = vormmaten(o["pb"], o["hb"])
        print(f"toets {lab}: R {np.round(o['R'], 2)}, theta {np.round(o['th']).astype(int)} gr; reconstructie SI {mr['SI']:.2f} Sk {mr['Sk']:+.2f}; per fase-bin SI {mb['SI']:.2f} Sk {mb['Sk']:+.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "toets": toets(); sys.exit(0)
    MAP = sys.argv[1] if len(sys.argv) > 1 else "."
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(11)
    print(f"Ribbelprofiel uit de fasen van de brede bulten op j f0 (f0 = 1/126 mm, breedte j x {S / F0:.2f} f0); artikelmodel _SR0, 4 zaden. Beschrijvend.")
    print("R_j = koppeling met de grondband (0 = willekeurig, 1 = vast); theta_j = gemiddelde fase t.o.v. j x grondband; nulpunt = ruis met hetzelfde spectrum (20 per opname).\n")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for k, (t0, t1, lab) in enumerate(((240, 360, "4-6 min"), (12600, 14400, "210-240 min"))):
        som, nul = Som(), [Som() for _ in range(5)]; nrec = 0
        for z in ZADEN:
            d = np.load(os.path.join(MAP, f"c23_z{z}_SR0.npz")); dx, dz = float(d["dx"]), float(d["dz"])
            for i in np.where((d["t"] >= t0 - 1e-9) & (d["t"] <= t1 + 1e-9))[0]:
                h = d["h"][i] * dz; som.voeg(h, dx); nrec += 1
                for g in range(5):
                    for _ in range(4): nul[g].voeg(surrogaat(h, rng), dx)
        o = som.uit(); mr = vormmaten(o["psi"], o["hr"]); mb = vormmaten(o["pb"], o["hb"])
        Rn = np.array([n.uit()["R"] for n in nul]); On = [n.uit() for n in nul]
        Skn = [vormmaten(q["psi"], q["hr"])["Sk"] for q in On]; Skb = [vormmaten(q["pb"], q["hb"])["Sk"] for q in On]
        print(f"{lab} ({nrec} opnamen)")
        for j in range(1, J + 1):
            print(f"   band {j} ({126 / j:5.1f} mm): <A> {o['Am'][j - 1]:.3f} mm, R {o['R'][j - 1]:.3f} (nulpunt {Rn[:, j - 1].min():.3f}-{Rn[:, j - 1].max():.3f}), theta {o['th'][j - 1]:+5.0f} gr")
        print(f"   reconstructie (gekoppeld deel): H {mr['H']:.2f} mm, SI {mr['SI']:.2f}, Sk {mr['Sk']:+.2f} (nulpunt Sk {min(Skn):+.2f}..{max(Skn):+.2f})")
        print(f"   ruw bed per fase-bin:           H {mb['H']:.2f} mm, SI {mb['SI']:.2f}, Sk {mb['Sk']:+.2f} (nulpunt Sk {min(Skb):+.2f}..{max(Skb):+.2f})\n")
        A = ax[k]; xs = o["psi"] / (2 * np.pi) * 126
        A.plot(xs, o["hr"], color="C0", lw=1.8, label=f"reconstructie (banden 1-{J}), SI {mr['SI']:.2f}, Sk {mr['Sk']:+.2f}")
        A.plot(o["pb"] / (2 * np.pi) * 126, o["hb"], "o-", color="C1", ms=3, lw=1, label=f"ruw bed per fase-bin, SI {mb['SI']:.2f}, Sk {mb['Sk']:+.2f}")
        for q in On[:3]: A.plot(q["psi"] / (2 * np.pi) * 126, q["hr"], color="0.7", lw=0.8)
        A.plot([], [], color="0.7", label="nulpunt (ruis, zelfde spectrum)")
        A.set_title(f"basismodel {lab}: gemiddelde vorm over één golf (126 mm), wind ->", fontsize=9, loc="left")
        A.set_xlabel("plaats in de golf (mm, uitgerekt naar 126 mm)"); A.set_ylabel("hoogte (mm)"); A.legend(fontsize=7.5, frameon=False); A.axhline(0, color="0.85", lw=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(HIER, "figuren", "bandfase.png"), dpi=140); print("figuur: figuren/bandfase.png")
