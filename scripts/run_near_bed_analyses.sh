#!/bin/bash
# Releases 1.3 and 1.3.1: the analyses of the near-bed article (Brugmans, in preparation: 'Near-bed transport determines wind ripple asymmetry
# in a grain-cell model') from the runs in runs/ (made with scripts/run_article_series.sh and the series in series.NEAR_BED).
# Usage:  bash scripts/run_near_bed_analyses.sh            (several hours on one core; most time goes to crest tracking)
# Text output in analysis/near_bed/output/, figures in analysis/near_bed/. The scripts are the ones used for the article; their
# comments and printed labels are in Dutch (reeks = series, zaad = seed, venster = time window, kam = crest, dal = trough,
# voortglijden = wind-driven sliding, kruipen = creep, sprongen = trajectories, windknip = cut-off for sliding, plafond = ceiling).
cd "$(dirname "$0")/.." || exit 1
A="$PWD/analysis/near_bed"; O="$A/output"; mkdir -p "$O"
export RUNS="$PWD/runs"; cd runs || exit 1
run() { out=$1; shift; echo "$(date '+%F %T') $out"; "$@" >> "$O/$out" 2>&1; }
rm -f "$O"/*.txt
# Table 1 (model column: rows OAL at 210-240 min) and the model reduction TK2 -> OAL (Table 2)
OPRUIM2=1 run model_reduction.txt python3 "$A/analyse_opruim.py" .
run model_reduction.txt python3 "$A/analyse_vormribbel.py" REEKS=TK2,OAL          # shape persistence per ripple (Rc16)
# Table 3 and Figure 4: wind modulation suppressed per transport path
run wind_paths.txt python3 "$A/analyse_proces.py" .
run wind_paths.txt python3 "$A/analyse_vormribbel.py" REEKS=OLPJ,OPS,OPG,OPK
# section 4.2: the ceiling D/(D - h) and Jackson-Hunt acceleration (OKW0 is not part of the release and is skipped)
run ceiling.txt python3 "$A/analyse_windoal.py" .
# section 4.2: the 12 degree cut-off for sliding
run cut_off.txt python3 "$A/analyse_windknip.py"
# Table 4 and Figure 5: displacement rules exchanged, with the pattern check
run displacement.txt python3 "$A/analyse_verplaatsing.py"
run displacement.txt python3 "$A/analyse_verplaatsing_patroon.py"
# section 4.3 and Figure 5: surface transport without saltation
run without_saltation.txt python3 "$A/analyse_zondersalt.py"
# sections 3.3 and 4.2: height of the wind perturbation on airborne grains (ZO.., ZB..)
run height_test.txt python3 "$A/analyse_hoogtesnede.py" .
# section 4.1: skewness in the first 30 min
run first_30_min.txt python3 "$A/analyse_begin_scheef.py" . OAL
# section 4.4 and Figures 6, 7: crest tracks, spacing and the transfer of spacing anomalies
run crest_tracks.txt python3 "$A/analyse_harmonica.py" REEKS=OAL,TK2
run crest_tracks.txt python3 "$A/analyse_harmonica_patroon.py" REEKS=OAL,TK2
# release 1.3.1. Sections 3.3, 4.1 and 5.2: onset and friction velocity (UB28-UB50; thresholds 0.25/0.30 mm added afterwards)
run onset.txt python3 "$A/analyse_ustar_begin.py" .
run onset_thresholds.txt python3 "$A/analyse_ustar_drempel.py" .
# release 1.3.1. Sections 3.3 and 4.5: size limits per wavelength band and crest minus trough per process (MGV, MG69, MG143, MG268, MGH)
run size_limits.txt python3 "$A/analyse_maatgrens.py" .
run size_limits_start.txt python3 "$A/analyse_maatgrens_begin.py" .
# release 1.3.1. Section 4.5: local aerodynamic entrainment from the crest (ALV5, ALV7, ALV9, ALH9 against MGV, MGH) and sliding over the crest (ALV9)
run entrainment.txt python3 "$A/analyse_aerolok.py" . .
run sliding_over_crest.txt python3 "$A/analyse_glijkam.py" .
# Figures 1-7 (English labels, terms of the article)
run figures.txt python3 "$A/reken_figuren_oal.py"
TERMEN=2 run figures.txt python3 "$A/maak_figuur_essentie.py" en
run figures.txt python3 "$A/maak_figuren_oal.py" 2,3
TERMEN=2 run figures.txt python3 "$A/maak_figuren_oal.py" 4,5
for f in maak_figuur_harmonica.py maak_figuur_kamafstand.py; do
  TAAL=en ESPL=1 HOOFD=OAL REEKS=OAL,TK2 LETTERS=1.45 TERMEN=2 run figures.txt python3 "$A/$f"
done
echo "$(date '+%F %T') done; output in analysis/near_bed/output/"
