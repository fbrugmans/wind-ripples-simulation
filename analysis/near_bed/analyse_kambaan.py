"""Hoe eindigen de banen op een kam? (12 dec. 2026, LEESMIJ; vooraf vastgelegd, beschrijvend, geen criteria; vraag Michiel/Brugmans)
Teller inslag naar baan (ontwikkel/kambaan, patch_kambaan.py): per opname van 5 s, per kolom en per klasse van de baanhoogte (hoogste punt boven het plaatselijke bed
< 1, 1-5, 5-20, >= 20 mm): aantal inslagen, som snelheid, daalhoek t.o.v. de x-as, inslaghoek t.o.v. het plaatselijke bed, verwacht en uitgevoerd aantal ejecties.
Ribbels per opname op het gemiddelde bed van begin en eind van de opname (gladgestreken over 2 mm), als analyse_kamverlies.py: prominentie 3 mm, H >= 2.5, zone +- 5 kolommen
rond de top (kam) en het laagste punt (dal). Reeksen: _IB (= _OAL, als _MGV) en _IBZ (= _IB zonder versnelling op de banen, MOD_ZC=-1000), zaden 271-274, venster 60-70 min.
Gebruik: python3 analyse_kambaan.py <ontwikkel/kambaan> [<werkmap met _MGV>]"""
import os, sys
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))   # release 1.3.2: analysis/measure.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HIER)), "model"))   # release 1.3.2: model/ripple_measure.py
import measure as M, ripple_measure as RM
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
WERK = sys.argv[2] if len(sys.argv) > 2 else None
TEST = os.environ.get("IB_TEST")   # alleen om de code te proberen op _IBV0 (lage drempels); geen uitkomst
ZADEN = (271,) if TEST else (271, 272, 273, 274); ZONE = 5
PROM, HMIN = (0.4, 0.4) if TEST else (3.0, 2.5)
REEKS = [("_IBV0", "toets")] if TEST else [("_IB", "_OAL (als _MGV)"), ("_IBZ", "zonder versnelling op de banen (MOD_ZC=-1000)")]
HKLAS = [(HMIN, 5, "H < 5"), (5, 7, "H 5-7"), (7, 99, "H >= 7"), (HMIN, 99, "alle")]
BKLAS = ("< 1", "1-5", "5-20", ">= 20")
NB = 20; SB = np.linspace(-1, 1, NB + 1)   # plaats langs de ribbel: dal -1 .. kam 0 (loef), kam 0 .. dal +1 (lij)

def run(f):
    q = np.load(f); dz = float(q["dz"]); dx = float(q["dx"])
    return dict(ib=q["ib"].astype(np.float64), H=q["ibh"].astype(np.float64) * dz, t=q["ibt"].astype(float), dx=dx, N=q["ibh"].shape[1])

def verwerk(R):
    """per hoogteklasse: som van ib over kamzones en dalzones (4, 6), aantal zone-opnamen; per plaatsvak (alle ribbels): som ib en aantal kolom-opnamen"""
    ib, H, N, dx = R["ib"], R["H"], R["N"], R["dx"]; x = np.arange(N) * dx
    Z = {lab: dict(k=np.zeros((4, 6)), d=np.zeros((4, 6)), n=0, h=[]) for _, _, lab in HKLAS}
    P = dict(s=np.zeros((NB, 4, 6)), n=np.zeros(NB))
    for i in range(1, len(R["t"])):
        hm = M.smooth(0.5 * (H[i - 1] + H[i])); hm -= hm.mean(); rip, _, _ = RM.ripples(x, hm, prom_frac=0.0, prom_min=PROM)
        for r in rip:
            if r["H"] < HMIN: continue
            kz = (r["c"] + np.arange(-ZONE, ZONE + 1)) % N; dzn = (r["t"] + np.arange(-ZONE, ZONE + 1)) % N
            for a, c, lab in HKLAS:
                if a <= r["H"] < c: Z[lab]["k"] += ib[i][:, :, kz].sum(2); Z[lab]["d"] += ib[i][:, :, dzn].sum(2); Z[lab]["n"] += 1; Z[lab]["h"].append(r["H"])
            S = int((r["t"] - r["c"]) % N); I = int((r["c2"] - r["t"]) % N)
            lee = (r["c"] + np.arange(0, S)) % N; sto = (r["t"] + np.arange(0, I)) % N
            for kol, s in ((lee, np.arange(S) / S), (sto, np.arange(I) / I - 1.0)):
                b = np.clip(np.digitize(s, SB) - 1, 0, NB - 1)
                for q_ in range(NB):
                    m_ = b == q_
                    if m_.any(): P["s"][q_] += ib[i][:, :, kol[m_]].sum(2); P["n"][q_] += m_.sum()
    return Z, P

def kenm(S):
    """S (4, 6): per inslag snelheid, daalhoek, inslaghoek, verwacht en uitgevoerd ejecties; aandeel per baanklasse"""
    n = S[:, 0].sum()
    return dict(n=n, f=S[:, 0] / n, v=S[:, 1].sum() / n, al=np.degrees(S[:, 2].sum() / n), th=np.degrees(S[:, 3].sum() / n), lam=S[:, 4].sum() / n, ej=S[:, 5].sum() / n,
                vc=S[:, 1] / np.maximum(S[:, 0], 1), thc=np.degrees(S[:, 3] / np.maximum(S[:, 0], 1)), ejc=S[:, 5] / np.maximum(S[:, 0], 1))

DT = 5 / 60; B = (2 * ZONE + 1)
print(__doc__.split("\n")[0]); print("Inslagen per mm per min; snelheid m/s; hoeken in graden (daalhoek t.o.v. de x-as, inslaghoek t.o.v. het plaatselijke bed); ejecties per inslag.\n")
if WERK and not TEST:
    for z in ZADEN:
        a = np.load(os.path.join(WERK, f"c23_z{z}_MGV.npz")); b = np.load(os.path.join(MAP, f"c23_z{z}_IB.npz")); k = int(np.sum(a["t"] <= b["t"][-1] + 1e-6))
        e = np.array_equal(a["t"][:k], b["t"]) and all(np.array_equal(a[q][:k], b[q]) for q in ("h", "ins", "gp")) and np.array_equal(a["h0"], b["h0"])
        print(f"V0 lang: _IB z{z} bit-gelijk aan _MGV tot {b['t'][-1]:.0f} s (h0, h, ins, gp): {e}")
    print()
UIT = {}
for s, oms in REEKS:
    res = [verwerk(run(os.path.join(MAP, f"c23_z{z}{s}.npz"))) for z in ZADEN]; UIT[s] = res
    dx = 0.4; b_mm = B * dx
    print(f"=== {s}: {oms}")
    print("  (A) kam tegen dal per hoogteklasse (gemiddeld over de zaden; [kam > dal in x/n zaden])")
    for _, _, lab in HKLAS:
        rij = [(Z[lab], kenm(Z[lab]["k"]), kenm(Z[lab]["d"])) for Z, P in res if Z[lab]["n"] > 0]
        if not rij: continue
        nr = sum(z_["n"] for z_, _, _ in rij); hgem = np.mean(np.concatenate([z_["h"] for z_, _, _ in rij]))
        g = lambda key, w: np.mean([r[1 if w == "k" else 2][key] for r in rij], 0)
        tel = lambda key: f"{sum(r[1][key] > r[2][key] for r in rij)}/{len(rij)}"
        ik = np.mean([z_["k"][:, 0].sum() / (z_["n"] * b_mm * DT) for z_, _, _ in rij]); idl = np.mean([z_["d"][:, 0].sum() / (z_["n"] * b_mm * DT) for z_, _, _ in rij])
        print(f"    {lab} ({nr} ribbel-opnamen, H gem. {hgem:.1f} mm)")
        print(f"      inslagen per mm per min    kam {ik:7.0f}  dal {idl:7.0f}  k/d {ik / idl:.2f}")
        print(f"      aandeel naar baanhoogte    kam {' '.join(f'{x:.3f}' for x in g('f', 'k'))}  dal {' '.join(f'{x:.3f}' for x in g('f', 'd'))}  ({', '.join(BKLAS)} mm)")
        for key, nm, fm in (("v", "snelheid", ".3f"), ("al", "daalhoek", ".1f"), ("th", "inslaghoek t.o.v. bed", ".1f"), ("lam", "ejecties verwacht", ".3f"), ("ej", "ejecties uitgevoerd", ".3f")):
            print(f"      {nm:26s} kam {format(g(key, 'k'), fm):>7s}  dal {format(g(key, 'd'), fm):>7s}  verschil {format(g(key, 'k') - g(key, 'd'), '+' + fm):>7s}  [kam > dal {tel(key)}]")
        print(f"      per baanklasse snelheid    kam {' '.join(f'{x:.3f}' for x in g('vc', 'k'))}  dal {' '.join(f'{x:.3f}' for x in g('vc', 'd'))}")
        print(f"      per baanklasse inslaghoek  kam {' '.join(f'{x:5.1f}' for x in g('thc', 'k'))}  dal {' '.join(f'{x:5.1f}' for x in g('thc', 'd'))}")
        print(f"      per baanklasse ejecties    kam {' '.join(f'{x:.3f}' for x in g('ejc', 'k'))}  dal {' '.join(f'{x:.3f}' for x in g('ejc', 'd'))}")
        # (B) ontleding van het verschil in uitgevoerde ejecties per inslag: samenstelling (aandeel per baanklasse) en binnen de klasse
        sam = np.mean([np.sum((r[1]["f"] - r[2]["f"]) * 0.5 * (r[1]["ejc"] + r[2]["ejc"])) for r in rij])
        bin_ = np.mean([np.sum(0.5 * (r[1]["f"] + r[2]["f"]) * (r[1]["ejc"] - r[2]["ejc"])) for r in rij])
        bk = np.mean([0.5 * (r[1]["f"] + r[2]["f"]) * (r[1]["ejc"] - r[2]["ejc"]) for r in rij], 0)
        print(f"      (B) verschil ejecties/inslag {g('ej', 'k') - g('ej', 'd'):+.3f} = samenstelling {sam:+.3f} + binnen de baanklasse {bin_:+.3f} (per klasse {' '.join(f'{x:+.3f}' for x in bk)})")
    # (C) langs de ribbel (alle ribbels), opgeteld over de zaden
    Ps = sum(P["s"] for Z, P in res); Pn = sum(P["n"] for Z, P in res)
    print("  (C) langs de ribbel (dal -1 .. kam 0 loef, kam 0 .. dal +1 lij; alle ribbels, zaden samen)")
    print(f"      {'plaats':>11s} {'inslagen':>8s} {'>=5 mm':>7s} {'v':>6s} {'daal':>5s} {'inslag':>6s} {'ej/ins':>6s} | ej/ins per baanklasse")
    for q_ in range(NB):
        k_ = kenm(Ps[q_])
        print(f"      {SB[q_]:+5.1f}..{SB[q_ + 1]:+4.1f} {Ps[q_][:, 0].sum() / (Pn[q_] * dx * DT):8.0f} {k_['f'][2:].sum():7.3f} {k_['v']:6.3f} {k_['al']:5.1f} {k_['th']:6.1f} {k_['ej']:6.3f} | {' '.join(f'{x:.3f}' for x in k_['ejc'])}")
    print()
if not TEST:
    print("=== (D) _IB tegen _IBZ: verschil kam - dal (gemiddeld over de zaden)")
    for _, _, lab in HKLAS:
        for s in ("_IB", "_IBZ"):
            rij = [(kenm(Z[lab]["k"]), kenm(Z[lab]["d"])) for Z, P in UIT[s] if Z[lab]["n"] > 0]
            if not rij: continue
            dv = np.mean([k_["v"] - d_["v"] for k_, d_ in rij]); de = np.mean([k_["ej"] - d_["ej"] for k_, d_ in rij]); dth = np.mean([k_["th"] - d_["th"] for k_, d_ in rij])
            print(f"    {lab:>8s} {s:5s}: snelheid {dv:+.3f} m/s, inslaghoek {dth:+.1f} gr, ejecties/inslag {de:+.3f}  ({len(rij)} zaden)")
