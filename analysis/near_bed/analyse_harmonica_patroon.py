"""PATROON VAN DE KAMAFSTANDEN IN RUIMTE EN TIJD (vastgelegd 27 nov. 2026, LEESMIJ; vraag Brugmans; beschrijvend, bestaande runs).
Sporen als analyse_harmonica.py. Op elk tijdstip de gevolgde kammen op volgorde (wind van links naar rechts, langs de positieve x-as); paar j = kam j en kam j+1 (benedenwinds),
afwijking a_j = g_j / gemiddelde g van dat tijdstip - 1.
(1) corr(a_j, a_{j+m}), m = 1..3; (2) autocorrelatie van a van hetzelfde paar na tau; (3) C(m, tau) = corr(a_j(t), a_{j+m}(t+tau)), m -3..+3 (+ = benedenwinds);
(4) H/gemiddelde van een kam tegen a_boven (afstand tot bovenwindse buur) en a_beneden, en verandering H/gem over 8 min tegen die afwijkingen (Spearman).
Gebruik: python3 analyse_harmonica_patroon.py [REEKS=TK2,TO2,SR0]"""
import sys, numpy as np
from scipy.stats import spearmanr
import analyse_harmonica as AH
TAUS = (1, 2, 4, 8, 16, 32, 64); TC = (0, 2, 4, 8, 16, 32); MS = (-3, -2, -1, 0, 1, 2, 3)

def opbouw(S):
    Ld, sp, HH = S["Ld"], S["sp"], S["HH"]; per = {}
    for k, r in enumerate(sp):
        for i, x in r.items(): per.setdefault(i, []).append((x % Ld, k))
    T = {}   # i -> (kammen in volgorde, a per paar, Hrel per kam)
    for i, lst in per.items():
        if len(lst) < 5: continue
        lst.sort(); xs = np.array([p[0] for p in lst]); ks = [p[1] for p in lst]
        g = (np.roll(xs, -1) - xs) % Ld; a = g / g.mean() - 1
        H = np.array([HH[k][i] for k in ks]); T[i] = (ks, a, H / H.mean())
    return T

def corr(p): p = np.array(p); return np.corrcoef(p[:, 0], p[:, 1])[0, 1] if len(p) > 20 else np.nan

def maten(S):
    T = opbouw(S); dt = S["dt"]; st = lambda tau: int(round(tau * 60 / dt))
    pa = {}   # paar-id -> {i: a}
    for i, (ks, a, _) in T.items():
        n = len(ks)
        for j in range(n): pa.setdefault((ks[j], ks[(j + 1) % n]), {})[i] = a[j]
    r1 = {m: corr([(a[j], a[(j + m) % len(a)]) for ks, a, _ in T.values() for j in range(len(a))]) for m in (1, 2, 3)}
    r2 = {tau: corr([(r[i], r[i + st(tau)]) for r in pa.values() for i in r if i + st(tau) in r]) for tau in TAUS}
    C = {}
    for m in MS:
        for tau in TC:
            q = []
            for i, (ks, a, _) in T.items():
                n = len(ks)
                for j in range(n):
                    Q = (ks[(j + m) % n], ks[(j + m + 1) % n]); rq = pa.get(Q)
                    if rq is not None and i + st(tau) in rq: q.append((a[j], rq[i + st(tau)]))
            C[(m, tau)] = corr(q)
    hb, hn, db, dn = [], [], [], []
    Hk = {}
    for i, (ks, a, Hr) in T.items():
        for j, k in enumerate(ks): Hk.setdefault(k, {})[i] = Hr[j]
    for i, (ks, a, Hr) in T.items():
        n = len(ks)
        for j, k in enumerate(ks):
            ab, an = a[(j - 1) % n], a[j]; hb.append((ab, Hr[j])); hn.append((an, Hr[j]))
            if i + st(8) in Hk[k]:
                d = Hk[k][i + st(8)] - Hr[j]; db.append((ab, d)); dn.append((an, d))
    sr = lambda p: spearmanr(np.array(p)[:, 0], np.array(p)[:, 1]).statistic
    return r1, r2, C, (sr(hb), sr(hn), sr(db), sr(dn)), len(pa)

if __name__ == "__main__":
    reeks = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("REEKS=")]
    reeks = reeks[0].split(",") if reeks else ["TK2", "TO2", "SR0"]
    print("Patroon van de kamafstanden in ruimte en tijd (analyse_harmonica_patroon.py; vastgelegd 27 nov. 2026; beschrijvend). 60-240 min, 4 zaden. Wind van links naar rechts.")
    print("a = afstand tot de benedenwindse buurkam / gemiddelde - 1. Zuivere ruis in de kampositie: corr(a_j, a_j+1) = -0.5.")
    for naam in reeks:
        R = [maten(AH.sporen(AH.pad(naam, z))) for z in AH.ZADEN if AH.pad(naam, z)]
        print(f"\n{naam} ({AH.OMS.get(naam, '')}), {len(R)} zaden")
        print("  (1) corr(a_j, a_j+m)      " + "  ".join(f"m={m}: " + " ".join(f"{r[0][m]:+.2f}" for r in R) for m in (1, 2, 3)))
        print("  (2) autocorr. paar na tau " + "  ".join(f"{t}': " + " ".join(f"{r[1][t]:+.2f}" for r in R) for t in TAUS))
        print("  (3) C(m, tau), gemiddeld over zaden (rijen tau in min, kolommen m; + = benedenwinds paar):")
        print("        tau " + "".join(f"{m:>7d}" for m in MS))
        for tau in TC:
            print(f"      {tau:5d} " + "".join(f"{np.nanmean([r[2][(m, tau)] for r in R]):+7.2f}" for m in MS))
        lab = ("H tegen a_boven", "H tegen a_beneden", "dH(8') tegen a_boven", "dH(8') tegen a_beneden")
        for q, l in enumerate(lab): print(f"  (4) {l:24s} " + " ".join(f"{r[3][q]:+.2f}" for r in R))
