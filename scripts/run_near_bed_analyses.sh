#!/bin/bash
# Releases 1.3 to 1.3.2: the analyses of the near-bed article (Brugmans, in preparation: 'Near-bed transport determines wind ripple asymmetry
# in a grain-cell model') from the runs in runs/ (made with scripts/run_article_series.sh and the series in series.NEAR_BED).
# Usage:  bash scripts/run_near_bed_analyses.sh            (several hours on one core; most time goes to crest tracking)
# Text output in analysis/near_bed/output/, figures in analysis/near_bed/. The scripts are the ones used for the article; their
# comments and printed labels are in Dutch (reeks = series, zaad = seed, venster = time window, kam = crest, dal = trough,
# voortglijden = wind-driven sliding, kruipen = creep, sprongen = trajectories, windknip = cut-off for sliding, plafond = ceiling).
cd "$(dirname "$0")/.." || exit 1
A="$PWD/analysis/near_bed"; O="$A/output"; mkdir -p "$O"
export RUNS="$PWD/runs" OUT="$O"; cd runs || exit 1   # OUT: intermediate files of release 1.3.2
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
# release 1.3.2. Section 4.5: height balance per process (MG..), impacts on crest and trough by trajectory height (IB, IBZ; IB against MGV),
# why a count over 30 s smears out the crest (IB)
run height_balance.txt python3 "$A/analyse_hoogtebalans.py" .
run kambaan.txt python3 "$A/analyse_kambaan.py" . .
run crest_smearing.txt python3 "$A/kamverlies_uitsmeer.py" .
# release 1.3.2. Wind and descending grains over the mean ripple: mature (IB, WP; 60-70 min) and during growth (GR; 2-3, 4-6, 9-11, 19-21 min,
# ripple thresholds scaled to the relief); Figures 8-10 of the article and the working figures in Dutch (nl) and English (en)
for taal in nl en; do TAAL=$taal run mechanism.txt python3 "$A/maak_figuur_mechanisme.py" .; done
for m in "g02 120 180 2–3" "g05 240 360 4–6" "g10 540 660 9–11" "g20 1140 1260 19–21"; do set -- $m   # same colour scale (6 m/s) for all moments
  for taal in nl en; do TAAL=$taal MECH_VMAX=6 MECH_RUN=GR MECH_T0=$2 MECH_T1=$3 MECH_SCHAAL=1 MECH_UIT=$1 \
    MECH_KOP="Wind en neerdalende korrels boven de gemiddelde ribbel tijdens de groei: $4 min (minimaal model, vlak bed, 4 zaden; profielpanelen op ware schaal)" \
    MECH_KOP_EN="Wind and descending grains over the mean ripple during growth: $4 min (minimal model, level bed, 4 seeds; profile panels at true scale)" \
    run mechanism.txt python3 "$A/maak_figuur_mechanisme.py" .; done
done
run growth_moments.txt python3 "$A/maak_figuur_groeimomenten.py"
for f in maak_figuur_groeimomenten.py maak_figuur_hoogtebalans.py maak_figuur_kamverlies.py; do TAAL=en run figures.txt python3 "$A/$f"; done
for f in maak_figuur_hoogtebalans.py maak_figuur_kamverlies.py; do run figures.txt python3 "$A/$f"; done
run figures.txt python3 "$A/figuren_hoogtegrens.py"                       # Figures 8-10 (figure8.pdf ... figure10.png)
# release 1.3.2. Video S1: 1-min windows of GR every 30 s from 0.5 to 21 min, then the mature ripple (GIF; MP4 on macOS)
mkdir -p "$O/mechanisme_anim"
for t in $(seq 30 30 1200); do n=$(printf "%04d" $((t + 30)))
  MECH_GEENFIG=1 MECH_RUN=GR MECH_T0=$t MECH_T1=$((t + 60)) MECH_SCHAAL=1 MECH_UIT=anim/t$n run animation.txt python3 "$A/maak_figuur_mechanisme.py" .
done
for taal in nl en; do TAAL=$taal run animation.txt python3 "$A/maak_animatie_mechanisme.py"; done
# Figures 1-7 (English labels, terms of the article)
run figures.txt python3 "$A/reken_figuren_oal.py"
TERMEN=2 run figures.txt python3 "$A/maak_figuur_essentie.py" en
run figures.txt python3 "$A/maak_figuren_oal.py" 2,3
TERMEN=2 run figures.txt python3 "$A/maak_figuren_oal.py" 4,5
for f in maak_figuur_harmonica.py maak_figuur_kamafstand.py; do
  TAAL=en ESPL=1 HOOFD=OAL REEKS=OAL,TK2 LETTERS=1.45 TERMEN=2 run figures.txt python3 "$A/$f"
done
echo "$(date '+%F %T') done; output in analysis/near_bed/output/"
