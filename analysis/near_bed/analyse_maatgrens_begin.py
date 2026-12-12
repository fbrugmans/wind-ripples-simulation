"""Aanvulling op analyse_maatgrens.py (achteraf, beschrijvend, 12 dec. 2026): de eerste minuut na het opleggen van de sinus.
In analyse_maatgrens.py valt het interval 30-60 s (waarin de sinus wordt opgelegd) weg. Hier: begin van dat interval = het bed direct na het opleggen (sin_na),
groei per band en proces (zelfde formule) voor de intervallen 30-60, 60-90 en 90-120 s, en kam min dal (ribbels van de opgelegde sinus).
Gebruik: python3 analyse_maatgrens_begin.py <map met runs>"""
import os, sys
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HIER)
MAP = sys.argv[1] if len(sys.argv) > 1 else "."
src = open(os.path.join(HIER, "analyse_maatgrens.py")).read().split('print("Wat begrenst')[0]
mg = {"__file__": os.path.join(HIER, "analyse_maatgrens.py")}; exec(compile(src, "analyse_maatgrens.py", "exec"), mg)
ZADEN = mg["ZADEN"]; BANDEN = mg["BANDEN"]; PROC = mg["PROC"]
print("Eerste 1.5 minuut na het opleggen van de sinus (achteraf, beschrijvend). Groei per band per uur; kam min dal in mm/min.\n")
for r, oms in [("MGV", "vlak bed"), ("MG69", "sinus 69 mm x 6 mm"), ("MG143", "sinus 143 mm x 6 mm"), ("MG268", "sinus 268 mm x 6 mm"), ("MGH", "sinus 143 mm x 12 mm")]:
    fs = [os.path.join(MAP, f"c23_z{z}_{r}.npz") for z in ZADEN]; fs = [f for f in fs if os.path.exists(f)]
    RS = []
    for f in fs:
        R = mg["run"](f); q = np.load(f)
        if R["sprong"] is not None:
            R["H"] = R["H"].copy(); R["H"][R["sprong"]] = q["sin_na"].astype(float) * R["dz"]; R["sprong"] = None
        RS.append(R)
    print(f"=== _{r}: {oms}  ({len(RS)} zaden)")
    SG = np.array([mg["bandgroei"](R) for R in RS]); t = RS[0]["t"]
    print(f"      {'interval':>9s} {'band mm':>8s} {'totaal':>8s} " + " ".join(f"{p:>10s}" for p in PROC))
    for i in (1, 2, 3):
        for bi, (a, b) in enumerate(BANDEN):
            v = SG[:, i, bi, :]; m = v.mean(0)
            print(f"      {f'{t[i-1]:.0f}-{t[i]:.0f} s':>9s} {f'{a}-{b}':>8s} {v.sum(1).mean():+8.1f} " + " ".join(f"{x:+10.1f}" for x in m))
    KD = [mg["kamdal"](R) for R in RS]
    print(f"      kam min dal  {'interval':>9s} {'ribbels':>7s} {'H':>5s} {'som':>7s} " + " ".join(f"{p:>10s}" for p in PROC))
    for i in (1, 2, 3):
        rows = [c for kd in KD for (hh, ll, c) in kd[i]]; hs = [hh for kd in KD for (hh, ll, c) in kd[i]]
        if not rows: print(f"                   {f'{t[i-1]:.0f}-{t[i]:.0f} s':>9s}       0"); continue
        m = np.mean(rows, 0)
        print(f"                   {f'{t[i-1]:.0f}-{t[i]:.0f} s':>9s} {len(rows):7d} {np.mean(hs):5.1f} {m.sum():+7.2f} " + " ".join(f"{x:+10.2f}" for x in m))
    print()
