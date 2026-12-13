# Wind Ripples Simulation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24815810.svg)](https://doi.org/10.5281/zenodo.24815810)

A two-dimensional numerical model of aeolian sand ripples: grains saltate in a wind profile that they slow down
themselves, impact, eject other grains, push bed grains forward (creep) and slide over the bed driven by the wind,
while the bed shear stress and the direction of the wind over the ripples follow from linear flow theory for a rough,
undulating bed. Ripples form from a flat bed with noise; their shape is not imposed.

This repository contains the model code and everything needed to reproduce the results of the research report

> Brugmans, F. (2026). How do wind ripples become asymmetric? A model study of initiation, size and shape. Research report,
> Zenodo, https://doi.org/10.5281/zenodo.24323843.

Release 1.1 adds the model code and the run settings of the article

> Brugmans, F. (in preparation). Near-bed transport determines wind ripple asymmetry in a grain-cell model.

which uses a minimal version of the model (series `OAL`, see [The near-bed article](#the-near-bed-article-releases-11-to-132)).
Release 1.2 adds the run settings of its test of the height at which the wind acceleration acts. Release 1.3 adds the
analysis scripts of that article (see [Analyses of the near-bed article](#analyses-of-the-near-bed-article-releases-13-to-132)).
Release 1.3.1 adds the series and analyses of its onset, size-limit and local-entrainment experiments, with two switches
that are off by default. Release 1.3.2 adds a counter of impacts by trajectory height (off by default; it does not change the bed),
the four counter series of the size-limit section and the scripts of its Figures 8–10 and Video S1.

The model results are compared with the ripples measured on the Hulshorster Zand, the Netherlands, by
Brugmans (1983), *Earth Surface Processes and Landforms* 8, 527–534, https://doi.org/10.1002/esp.3290080604.

## Requirements

- macOS or Linux with `clang` (the C part is built automatically on first use with `clang -O3 -shared -fPIC`)
- Python 3 with NumPy, SciPy, Matplotlib and Pillow

The article runs were made on an Apple M1 with Apple clang 21, Python 3.14, NumPy 2.4, SciPy 1.17 and Matplotlib 3.10.
Each run uses one processor core.

## Quick start

```bash
python3 tests/test_reproduce.py          # about half a minute: checks that the first 60 s are bit-identical to the article run
python3 run_model.py 271                 # the article model, seed 271, 4 hours of model time (about 2 hours of computing)
python3 run_model.py 271 SR0 TEIND=600   # the same, 10 minutes of model time
python3 run_model.py 271 SG0             # the article model without wind-driven sliding
python3 tests/test_reproduce_minimal.py  # release 1.1: the same check for the minimal model of the near-bed article
python3 run_model.py 271 OAL             # the minimal model of the near-bed article, seed 271, 4 hours of model time
```

Output goes to `runs/`: `c23_z<seed>_<series>.npz` and a manifest `….manifest.json` with the settings, the hashes of the
source files, the software versions and the hash of the output.

Bit-identity with the article runs is expected with clang on Apple silicon. With another compiler or processor small
floating-point differences can grow over time; the runs are then statistically equivalent but not identical.

## Reproducing the article

```bash
bash scripts/run_article_series.sh       # all 37 series x 4 seeds (several days on 3 cores; restartable)
bash scripts/run_article_analyses.sh     # numbers, tables and figures from the runs
```

`JOBS=6 bash scripts/run_article_series.sh SR0 SG0` runs only some series, with 6 runs at a time. Text output of the
analyses goes to `analysis/output/`, figures to `analysis/figures/`. Which script gives which table or figure is noted in
`scripts/run_article_analyses.sh`.

| Series | Description | Used for |
| --- | --- | --- |
| SR0 | the article model: wind from the theory for a rough bed (z0 = 0.1 mm), streamlines follow the bed | all results |
| SL16 | SR0 continued to 16 hours | Table 4, Figure 3 |
| SG0 | SR0 without wind-driven sliding | Table 8, sliding on and off |
| SR5, SQ0, SQ5, SQ8, SQ3 | with an imposed wind shadow and/or without the streamlines | Tables 7 and 8, wind shadow |
| PKO, PKS, CO10, CO25, CO50 | wind with a viscous sublayer and curvature correction; cohesion | Tables 7 and 8 |
| NMO, NMS, KAO, KAS, ABO, ABS, AZO, AZS, VLO, VLS, BRLO, BRLS | earlier model versions compared in the article | Tables 7 and 8 |
| RN, RA, RB (31/50, K/L) | initiation from a flat bed (RN) and with an imposed ripplet of 35 mm (RA) or 102 mm (RB), at u* 0.31 and 0.50 m/s | Table 3, Discussion |

The complete settings of each series are in `series.py`.

## The near-bed article (releases 1.1 to 1.3.2)

The near-bed article starts from the calibrated model (`TK2`: the article model above with a wall height of 2 layers
and half the pushes per impact) and removes the rules that the shape does not need. What remains is the minimal model
`OAL`: one grain class (176 µm), no streamline following, no extra air-stress cap, no mirrored upwind impacts, pushes
always downwind and no step blocking. Wind-driven sliding is the only process beyond saltation, impacts, creep and
avalanching. Appendix B of the article (Table B1) lists the series names below. Run all its series with

```bash
bash scripts/run_article_series.sh $(python3 -c "import series; print(' '.join(series.NEAR_BED))")
```

| Series | Description | Used for |
| --- | --- | --- |
| TK2 | the calibrated model | model reduction (reference) |
| OAL | the minimal model | Table 1, Figures 1–3, 6, 7; reference of the other series |
| OKT, OKA, ONR, OST, OEK, OUA | the calibrated model with one rule removed: pushes always downwind, rebound not mirrored, no air-stress cap, no streamline following, one grain class, no step blocking (OUA: seed 271 only) | model reduction |
| OGL | the calibrated model without wind-driven sliding | model reduction (comparator) |
| OLW0 | the minimal model with the ceiling D/(D − h) only (no wind acceleration from flow theory) | §4.2, ceiling |
| OLPJ | the minimal model without the ceiling | Table 3 and Figure 4 (reference) |
| OPS, OPG, OPK | OLPJ with the wind acceleration suppressed on airborne trajectories, on sliding or on the creep distance | Table 3, Figure 4 |
| OLP0 | OLPJ without wind acceleration anywhere | Table 3, Figure 4 |
| OWK0 | the minimal model without the 12° cut-off for sliding | §4.2, cut-off |
| VKG, VGK, VOM | displacement rules exchanged: pushed grains move by the sliding rule, sliding grains move by the creep rule, both | Table 4, Figure 5 |
| VKGH, VGKH, VOMH | the same with the flat-bed transport of the altered process matched | Table 4 |
| ZS1–ZS5 | without saltation: bed shear velocity of sliding 0.203 or 0.35 m/s, roughness length 0.1 or 0.007 mm; ZS5 with the creep rule for sliding grains | §4.3, Figure 5 |
| ZO05, ZO10, ZO20, ZO40 | release 1.2: OLPJ with the wind acceleration on airborne grains only below 5, 10, 20 or 40 mm above the local bed; sliding and creep distance keep it | §3.3, §4.2 (height of the perturbation) |
| ZB05, ZB10, ZB20, ZB40 | release 1.2: OLPJ with the wind acceleration on airborne grains only above 5, 10, 20 or 40 mm; sliding and creep distance without it | §3.3, §4.2 (height of the perturbation) |
| UB28, UB35, UB42, UB50 | release 1.3.1: OAL at u* = 0.28, 0.35, 0.42 or 0.50 m/s, 30 min, a record every 5 s | §3.3, §4.1, §5.2 (onset and friction velocity) |
| MGV | release 1.3.1: OAL with the per-process counter (`GPKOL`), 2 h | §3.3, §4.5 (size limits) |
| MG69, MG143, MG268, MGH | release 1.3.1: MGV with a sine imposed at 30 s: wavelength 69, 143 or 268 mm and crest-to-trough height 6 mm; MGH 143 mm and 12 mm | §3.3, §4.5 (size limits) |
| ALV5, ALV7, ALV9 | release 1.3.1: MGV with local aerodynamic entrainment from 30 s at a rate of 10⁵, 10⁷ or 10⁹ grains per m² per s per Pa, with its per-column counter (`AEKOL`) | §4.5 (entrainment from the crest) |
| ALH9 | release 1.3.1: MGH with local aerodynamic entrainment at 10⁹ | §4.5 (entrainment from the crest) |
| IB | release 1.3.2: OAL (level bed, = MGV up to 70 min) with `GPKOL` and the impact-by-trajectory counter (`IBAAN`) recorded every 5 s in 60–70 min | §3.3, §4.5, Figure 10 (crest and trough) |
| IBZ | release 1.3.2: IB without the wind acceleration on airborne grains (`MOD_ZC=-1000`) | §4.5, Figure 10 |
| GR | release 1.3.2: OAL, 21 min, `IBAAN` from the start and the grain-borne momentum flux by height (`TPTEL`) | §4.5, Figure 9, Video S1 (growth) |
| WP | release 1.3.2: OAL, 70 min, `TPTEL` (wind profile with grain feedback for the mature ripple; the article uses seed 271) | §4.5, Figures 9, 10, Video S1 |

The first 60 s of every series are bit-identical to the article runs. The wind-modulation series (`OLPJ`, `OPS`, `OPG`,
`OPK`, `OLP0`) ran for four hours; the article uses 90–120 min. Two runs of `OLP0` were stopped for lack of computational
progress: seed 272 after 95 min (excluded) and seed 274 after 140 min. The height series (`ZO..`, `ZB..`, release 1.2) run for
two hours; the article uses 90–120 min and the pre-specified test at 20 mm. Seed 271 of `ZB20` was stopped after 12 h of computing
time (forms at the scale of the domain) and is not used. The series of release 1.3.1 (`UB..`, `MG..`, `AL..`) are bit-identical to the
article runs in their first 60 s (`UB..`) or 90 s, which includes imposing the sine and switching on local entrainment at 30 s.
The counter series of release 1.3.2 (`IB`, `IBZ`, `GR`, `WP`) are bit-identical to the article runs in their first 90 s, including the
impact counter of `GR`; the article runs themselves give the same bed as `MGV` (`IB`, up to 70 min) and as `IB` (`GR` up to 21 min, `WP` up to 70 min).

### Analyses of the near-bed article (releases 1.3 to 1.3.2)

```bash
bash scripts/run_near_bed_analyses.sh     # numbers, tables and figures of the near-bed article from the runs in runs/
```

The scripts in `analysis/near_bed/` are the ones used for the article, unchanged except for where they look for runs (the
folder in the environment variable `RUNS`, by default the current folder). Their comments and printed labels are in Dutch;
`scripts/run_near_bed_analyses.sh` notes which output file gives which table, section or figure. Text output goes to
`analysis/near_bed/output/`, figures to `analysis/near_bed/`. The scripts contain the crest detection, the skewness measure
Sk (`analyse_bandfase.py`, `analyse_robuust_e.py`), the noise surrogates (`analyse_fase.py`), the pattern check
(`analyse_zondersalt.patroon`) and the crest tracking (`analyse_harmonica.py`, `analyse_kamsporen.py`). Run from the release
runs, they reproduce the numbers of the article; `analyse_windoal.py` also lists a comparison series `OKW0` that is not
part of the release and is skipped. `analyse_verplaatsing_patroon.py` was written for this release to reproduce an inline
pattern check of the article (the patterns in Table 4); `hoogtesnede_v0.txt` records the bit-identity check that replaced the
pre-specified path-noise condition of the height test.

Release 1.3.1 adds `analyse_ustar_begin.py` and `analyse_ustar_drempel.py` (onset and friction velocity, series `UB..`),
`analyse_maatgrens.py` and `analyse_maatgrens_begin.py` (size limits: growth per wavelength band and crest-minus-trough change per
process, series `MGV`, `MG..`, `MGH`), `analyse_aerolok.py` (local aerodynamic entrainment, series `AL..` against `MGV` and `MGH`)
and `analyse_glijkam.py` (sliding over the crest in `ALV9`). Run from the release runs, they reproduce the stored output byte for byte.

Release 1.3.2 adds the scripts of the height balance and the crest–trough comparison of §4.5: `analyse_hoogtebalans.py` (growth of the
main band per process, series `MG..`), `analyse_kambaan.py` (impacts on crest and trough by trajectory height, `IB`, `IBZ`, against `MGV`),
`kamverlies_uitsmeer.py` (why a count over 30 s smears out the crest), `maak_figuur_mechanisme.py` (wind and descending grains over the mean
ripple, `IB`/`WP` or `GR` in a time window), `maak_figuur_groeimomenten.py`, `maak_figuur_hoogtebalans.py`, `maak_figuur_kamverlies.py`,
`figuren_hoogtegrens.py` (Figures 8–10 of the article) and `maak_animatie_mechanisme.py` (Video S1; the MP4 is written with
`png_naar_mp4.swift`, which needs macOS; elsewhere only the GIF is made). Intermediate files go to the folder in the environment variable
`OUT` (the script sets it to `analysis/near_bed/output/`). Run on the article runs, they reproduce the stored numbers, figures and video.

## Repository structure

| Path | Contents |
| --- | --- |
| `model/wind_korrel.c`, `model/wind_korrel.py` | the grain model (C) and its Python wrapper: grains in the air, impact, creep, wind-driven sliding, avalanching, wind over the ripple |
| `model/run_fetch.py`, `model/run_factor.py` | a model run: settings, the bed of 2140 mm, records every 30 s |
| `model/ripple_measure.py` | crests, troughs and ripple geometry of a profile |
| `model/tabel_vandriest_*.npz` | tables A(k), B(k) for the wind with a viscous sublayer (only for the comparison series) |
| `run_model.py`, `series.py` | start a run; the settings of all series |
| `tests/` | the reproduction tests (article model; minimal model of the near-bed article) and their references |
| `analysis/` | the analyses of the research report; `measure.py` holds the measuring rule |
| `analysis/near_bed/` | release 1.3: the analyses and figure scripts of the near-bed article |
| `analysis/figures/` | the figure scripts and the photograph of Figure 2 |
| `scripts/` | run all series; run all analyses of the report (`run_article_analyses.sh`) or of the near-bed article (`run_near_bed_analyses.sh`) |

## Settings

Settings are passed to the model code as environment variables. Their names are Dutch, as in the manifests of the
article runs; extra `NAME=value` arguments of `run_model.py` override the series settings. The most important:

| Setting | Article value | Meaning |
| --- | --- | --- |
| `USTAR` | 0.35 | shear velocity above the transport layer (m/s) |
| `TEIND` | 14400 | model time (s) |
| `OPNAME_DT` | 30 | seconds between records |
| `NAAMSUF` | `_<series>` | suffix of the output name |
| `CVAR` | C23 | grain and collision rules (three grain classes, Beladjine et al. 2007) |
| `KORRELMASSA` | 1 | a filled cell is one grain of its class (*korrel* = grain) |
| `VLAGEN` | 0 | gusts (*vlagen*) off |
| `PCR` | 0.2116 | creep: mean number of bed grains pushed per impact |
| `KRUIP_INSLAG` | 0 | creep distance scaled with the local impact rate (*kruip* = creep, *inslag* = impact) |
| `KRUIP_TERUG`, `KAATS_TERUG` | 1 | creep and rebound in the direction of motion of the impacting grain (*kaatsen* = rebound) |
| `WINDROL`, `WR_ZETA` | 2, 1e9 | wind-driven sliding on, and its rate (grains per m² per s) |
| `WAND` | 3 | a grain hitting the side of a higher column rebounds from it (*wand* = wall) |
| `CEL_TOREN` | tan | toppling rule for columns (*toren* = tower) |
| `TILT_PLUS`, `HOEK_LSQ_KOL` | 1, 12 | impact and take-off angles relative to the bed slope over 12 columns (9.6 mm) |
| `MOD_AB`, `MOD_Z0` | 1, 0.1 | wind acceleration from the theory for a fully rough bed, roughness length (mm) |
| `STROOM` | 1 | streamlines follow the bed (*stroomlijn* = streamline) |
| `OMH_GR` | – | imposed wind shadow: line at this angle (degrees) behind each crest (*omhullende* = envelope) |
| `COHESIE` | 0 | cohesion number (*cohesie*) |

Settings used by the near-bed article (release 1.1; minimal model `OAL` values):

| Setting | `OAL` value | Meaning |
| --- | --- | --- |
| `TOREN` | 2 | wall height of the toppling rule in layers (default 3) |
| `PCR` | 0.1058 | mean number of bed grains pushed per impact (half the article value) |
| `STROOM` | 0 | streamlines do not follow the bed |
| `KRUIP_TERUG`, `KAATS_TERUG` | 0 | pushes always downwind; rebound after an upwind impact not mirrored |
| `TF_BEGRENS` | 0 | no cap on the air shear stress per height level |
| `EEN_KORREL` | 1 | one grain class (*één korrel* = one grain) |
| `KB_MM` | 99 | height of the step that stops a pushed grain (mm); 99 = no step blocking |
| `PLAFOND` | 1 | the ceiling D/(D − h) with D = 107 mm (*plafond* = ceiling); 0 = omitted |
| `MOD_F` | – | 0 = no wind acceleration from flow theory |
| `MOD_ZC` | – | wind acceleration on airborne grains only below (> 0) or only above (< 0) this height in mm; −1000 = none in the air |
| `MOD_FG` | – | 0 = no wind acceleration for wind-driven sliding |
| `KRUIP_WIND` | 1 | wind factor f² on the creep distance; 0 = off |
| `WINDKNIP`, `WINDKNIP_HOEK` | 1, 12 | cut-off for sliding behind obstacles (*windknip*), and its angle in degrees; `WINDKNIP=0` = no cut-off |
| `KRUIP_GLIJ`, `KG_N` | 0, 2 | pushed grains move by the sliding rule after an initial push of `KG_N` columns |
| `GLIJ_KRUIP` | 0 | sliding grains move by the creep rule (*glijden* = sliding) |
| `WR_UB` | – | bed shear velocity of wind-driven sliding (m/s); default from Owen (1964): 0.8 × the threshold of fine sand |
| `SALTATIE` | 1 | 0 = no aerodynamic entrainment into saltation |
| `GPKOL` | 0 | counter: per record and column the cells removed and deposited by each process (`gp`) |
| `BED_SINUS`, `SINUS_T` | –, 0 | imposed sine `n,a` (wavelength 2140/n mm, amplitude a mm); release 1.3.1: `SINUS_T` > 0 imposes it at that time (s) instead of at the start |
| `AERO_LOKAAL`, `AERO_LOK_T`, `AERO_ZETA` | 0, 0, 1e5 | release 1.3.1: local aerodynamic entrainment per column (the stress of the accelerated wind against the threshold of the top grain) from `AERO_LOK_T` s, at rate `AERO_ZETA` (grains per m² per s per Pa); default off: entrainment in a random column against the domain-mean bed stress |
| `AEKOL` | 0 | release 1.3.1 counter: grains entrained by the wind per record and column (`ae`) |
| `IBAAN`, `IB_T0`, `IB_T1`, `IB_DT` | 0, 3600, 4200, 5 | release 1.3.2 counter: impacts by the apex height of the trajectory above the local bed (< 1, 1–5, 5–20, ≥ 20 mm), per record of `IB_DT` s in the window `IB_T0`–`IB_T1` s (`ib`, `ibh`, `ibt`) |
| `TPTEL` | 0 | counter: grain-borne momentum flux by height, averaged per record (`tp`, `tp_u`, `tp_z`) |

The code contains further switches from the development of the model (variants and diagnostic counters). They are off
by default; with a switch off, the result is bit-identical to the run without it. Variable and function names inside the
code are partly Dutch; comments and output are in English.

## Output

Each run writes a compressed NumPy file. The main arrays (one row per record):

| Key | Contents |
| --- | --- |
| `t` | time of each record (s) |
| `h` | bed height per column, in layers; multiply by `dz` (mm) |
| `h0` | initial bed |
| `dx`, `dz` | cell size (mm) |
| `ins`, `kr` | impacts and creep departures per column in the window before the record |
| `top` | grain class of the top grain per column (0 = 176 µm, 1 = 334 µm, 2 = 488 µm) |
| `skr` | sum of the creep distances in the window (m) |
| `wr` | wind-driven sliding in the window: number of sliding grains, sum of the sliding distance (m) |
| `U` | mean wind speed of the gust series in the window (m/s; only meaningful with gusts) |
| `kg` | release 1.1, `KRUIP_GLIJ`: pushes, columns travelled and stops in the cut-off in the window |
| `gp` | `GPKOL`: cells removed and deposited per process and column in the window (row 2c removed, row 2c + 1 deposited, for c = 0 other, 1 creep, 2 sliding, 3 avalanche, 4 landing, 5 departure) |
| `ae` | release 1.3.1, `AEKOL`: grains entrained by the wind per column in the window |
| `sin_t`, `sin_voor`, `sin_na` | release 1.3.1, `SINUS_T`: time of imposing the sine, bed just before and just after |
| `ib`, `ibh`, `ibt` | release 1.3.2, `IBAAN`: per record, class of apex height (4) and column, the number of impacts and the sums of impact speed (m/s), descent angle to the x-axis and impact angle to the local bed (rad), expected and executed ejections; the bed at the end of each record (layers) and its time |
| `tp`, `tp_u`, `tp_z` | `TPTEL`: grain-borne momentum flux per height level, the friction velocity, and the heights of the levels |

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The figures and the photograph are released under CC BY 4.0.
How to cite this software is given in `CITATION.cff`. The software is archived at Zenodo from release 1.1.0 on:
release 1.1.0 https://doi.org/10.5281/zenodo.24815811, release 1.2.0 https://doi.org/10.5281/zenodo.24868698,
release 1.3.0 https://doi.org/10.5281/zenodo.25085094, release 1.3.1 https://doi.org/10.5281/zenodo.25133143,
release 1.3.2 https://doi.org/10.5281/zenodo.25158196,
all versions https://doi.org/10.5281/zenodo.24815810.
Release 1.1.0 reproduces the results of release 1.0.0 bit-identically and adds the code and settings of the near-bed article.
Release 1.2.0 leaves the model code unchanged and adds the series of the height test (`ZO..`, `ZB..`); their first 60 s are
bit-identical to the article runs.
Release 1.3.0 leaves the model code and the series unchanged and adds the analysis scripts of the near-bed article.
Release 1.3.1 adds two switches that are off by default (`SINUS_T`; local aerodynamic entrainment with `AERO_LOKAAL`, `AERO_ZETA`,
`AERO_LOK_T` and the counter `AEKOL`); with them off, both reproduction tests remain bit-identical. It adds the series `UB..`, `MG..`
and `AL..` and their analysis scripts.
Release 1.3.2 adds the counter `IBAAN` (impacts by trajectory height; off by default, and with it on the bed is unchanged), the series
`IB`, `IBZ`, `GR` and `WP`, and the scripts of Figures 8–10 and Video S1 of the near-bed article; both reproduction tests remain bit-identical.
The DOI https://doi.org/10.5281/zenodo.24323843 belongs to the research report, not to the software.

The model code, the runs, the analyses and the figures were made with Claude (Anthropic), at the direction of and in
consultation with the author, who set the questions, the experiments and the choices and judged every result.
