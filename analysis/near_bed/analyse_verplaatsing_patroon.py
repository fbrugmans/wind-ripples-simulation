"""Pattern check for the displacement exchange (Table 4 of the near-bed article: which runs have a qualifying pattern).
Release 1.3: written afterwards to reproduce startscripts/verplaatsing_patroon.txt of the project (3 Dec. 2026), which was made with an
inline script. Uses the pattern definition of analyse_zondersalt.patroon (rms >= 0.5 mm, spectral peak inside the band and >= 5 x the median).
Window 210-240 min; also the rms of the bed at 30 min (single record at 1800 s).  Usage (in the folder with the runs, or RUNS=<folder>):
    python3 analyse_verplaatsing_patroon.py"""
import os, sys, importlib.util
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__)); RUNS = os.environ.get("RUNS", "."); sys.argv = sys.argv[:1]
s = importlib.util.spec_from_file_location("az", os.path.join(HIER, "analyse_zondersalt.py")); AZ = importlib.util.module_from_spec(s); s.loader.exec_module(AZ)
print("Pattern per run (definition of analyse_zondersalt.patroon), window 210-240 min: rms bed (mm) / peak wavelength (mm) / peak:median / pattern yes-no;")
print("in brackets the rms at 30 min.")
for n in ("OAL", "VKG", "VGK", "VOM", "VKGH", "VGKH", "VOMH"):
    out, k = [], 0
    for z in (271, 272, 273, 274):
        h, dx = AZ.bed(RUNS, n, z, *AZ.VENSTER[:2]); rms, lam, rel, ok = AZ.patroon(h, dx)
        h30, _ = AZ.bed(RUNS, n, z, 1800, 1800); k += ok
        out.append(f"z{z} {rms:.2f}/{lam:.0f}/{rel:.0f}/{'yes' if ok else 'no'} (30m {float(np.mean(h30.std(axis=1))):.2f})")
    print(f"  {n:5s} " + "  ".join(out) + f"   pattern {k}/4")
