"""The run series of the article: complete settings per series (passed to the model code as environment variables).

Each series was run with seeds 271, 272, 273 and 274. The series name is also the suffix of the output file
(c23_z<seed>_<series>.npz). SR0 is the article model; the other series are the variants compared in the article
(Tables 3, 4, 7 and 8 and the sections on the wind shadow and initiation).
"""

# Common grain and bed rules of all series.
_CORE = dict(CVAR="C23", KORRELMASSA="1", VLAGEN="0", SPLASH_FAC="1.0", WAND="3", CEL_TOREN="tan", TILT_PLUS="1",
             HOEK_LSQ_KOL="12", PCR="0.2116", WINDROL="2", WR_ZETA="1000000000.0", TEIND="14400")

# Earlier model versions (fixed A and B for the wind, creep distance scaled with the local impact rate).
_EARLY = dict(_CORE, KRUIP_INSLAG="1")
_MIRROR = dict(_EARLY, KRUIP_TERUG="1", KAATS_TERUG="1")      # + creep and rebound in the direction of the impacting grain

# Later versions: creep distance not scaled with the impact rate.
_LATE = dict(_CORE, KRUIP_INSLAG="0", KRUIP_TERUG="1", KAATS_TERUG="1", MOD_UB="0.20", MOD_KROM="7")
_VISCOUS = dict(_LATE, MOD_AB="2")                            # wind with viscous sublayer (van Driest) and curvature correction
_ROUGH = dict(_LATE, MOD_AB="1", MOD_Z0="0.1")                # wind from the theory for a fully rough bed, z0 = 0.1 mm
ARTICLE = dict(_ROUGH, STROOM="1")                            # + streamlines follow the bed: the article model

SHADOW = dict(OMH_GR="5.0")                                   # imposed wind shadow: straight line 5 degrees below the horizontal

SERIES = {
    # the article model
    "SR0": ARTICLE,
    "SL16": dict(ARTICLE, TEIND="57600"),                     # the same, 16 hours
    "SG0": dict(ARTICLE, WINDROL="0"),                        # without wind-driven sliding
    "SR5": dict(ARTICLE, **SHADOW),
    # rough bed, without streamlines
    "SQ0": _ROUGH, "SQ5": dict(_ROUGH, **SHADOW), "SQ8": dict(_ROUGH, OMH_GR="8.0"), "SQ3": dict(_ROUGH, OMH_GR="3.0"),
    # viscous sublayer and curvature correction
    "PKO": _VISCOUS, "PKS": dict(_VISCOUS, **SHADOW),
    "CO10": dict(_VISCOUS, COHESIE="0.1"), "CO25": dict(_VISCOUS, COHESIE="0.25"), "CO50": dict(_VISCOUS, COHESIE="0.5"),
    # earlier versions (creep distance scaled with the local impact rate)
    "NMO": _EARLY, "NMS": dict(_EARLY, **SHADOW),                                   # fixed A = 3, B = 1
    "KAO": _MIRROR, "KAS": dict(_MIRROR, **SHADOW),                                 # + mirrored rebound
    "ABO": dict(_MIRROR, MOD_AB="1"), "ABS": dict(_MIRROR, MOD_AB="1", **SHADOW),   # rough bed, z0 of sand at rest (d/30)
    "AZO": dict(_MIRROR, MOD_AB="1", MOD_Z0="0.1"), "AZS": dict(_MIRROR, MOD_AB="1", MOD_Z0="0.1", **SHADOW),   # rough bed, z0 0.1 mm
    "VLO": dict(_MIRROR, MOD_AB="2", MOD_UB="0.20"), "VLS": dict(_MIRROR, MOD_AB="2", MOD_UB="0.20", **SHADOW), # viscous sublayer
    "BRLO": dict(_MIRROR, MOD_AB="2", MOD_UB="0.20", MOD_KROM="7"),                  # viscous sublayer + curvature correction
    "BRLS": dict(_MIRROR, MOD_AB="2", MOD_UB="0.20", MOD_KROM="7", **SHADOW),
}

# Initiation (Table 3 and the imposed ripplets in the Discussion): the article model at u* 0.31 and 0.50 m/s,
# K = first 120 s with a record every second, L = 30 minutes with a record every 5 s;
# RN flat bed, RA ripplet of 35 mm (61 waves in the bed), RB ripplet of 102 mm (21 waves), two grains high.
for _u in ("31", "50"):
    for _k, _sin in (("RN", None), ("RA", "61,0.2"), ("RB", "21,0.2")):
        for _len, _t, _dt in (("K", "120", "1"), ("L", "1800", "5")):
            _s = dict(ARTICLE, USTAR=f"0.{_u}", TEIND=_t, OPNAME_DT=_dt)
            if _sin: _s["BED_SINUS"] = _sin
            SERIES[f"{_k}{_u}{_len}"] = _s

# --- Release 1.1: the near-bed article (Brugmans, in prep., "Near-bed transport determines wind ripple asymmetry").
# CALIBRATED: the fuller calibrated model (wall height 2 layers, half the pushes per impact). MINIMAL: the minimal model of that
# article (one grain class, no streamline following, no extra air-stress cap, no mirrored upwind impacts, pushes always downwind,
# no step blocking). Wind modulation series omit the ceiling D/(D - h) (PLAFOND=0).
CALIBRATED = dict(ARTICLE, TOREN="2", PCR="0.1058")
MINIMAL = dict(CALIBRATED, STROOM="0", KRUIP_TERUG="0", KAATS_TERUG="0", TF_BEGRENS="0", EEN_KORREL="1", KB_MM="99")
_NOCEIL = dict(MINIMAL, PLAFOND="0")
_ROUGH_NB = dict(MINIMAL, SALTATIE="0")                       # without saltation (no aerodynamic entrainment)
SERIES.update({
    "TK2": CALIBRATED, "OAL": MINIMAL,
    # model reduction: one rule of the calibrated model removed at a time (OUA: seed 271 only)
    "OKT": dict(CALIBRATED, KRUIP_TERUG="0"), "OKA": dict(CALIBRATED, KAATS_TERUG="0"), "ONR": dict(CALIBRATED, TF_BEGRENS="0"),
    "OST": dict(CALIBRATED, STROOM="0"), "OEK": dict(CALIBRATED, EEN_KORREL="1"), "OUA": dict(CALIBRATED, KB_MM="99"),
    "OGL": dict(CALIBRATED, WINDROL="0"),                    # without wind-driven sliding (comparator)
    # wind modulation (Table 2): ceiling only, no ceiling (reference), and suppressed per pathway
    "OLW0": dict(MINIMAL, MOD_F="0"), "OLPJ": _NOCEIL, "OLP0": dict(_NOCEIL, MOD_F="0"),
    "OPS": dict(_NOCEIL, MOD_ZC="-1000"), "OPG": dict(_NOCEIL, MOD_FG="0"), "OPK": dict(_NOCEIL, KRUIP_WIND="0"),
    "OWK0": dict(MINIMAL, WINDKNIP="0"),                      # sliding without the 12-degree cut-off
    # displacement rules exchanged (Table 3); H = flat-bed transport matched
    "VKG": dict(MINIMAL, KRUIP_GLIJ="1"), "VGK": dict(MINIMAL, GLIJ_KRUIP="1"), "VOM": dict(MINIMAL, KRUIP_GLIJ="1", GLIJ_KRUIP="1"),
    "VKGH": dict(MINIMAL, KRUIP_GLIJ="1", PCR="1.3329"), "VGKH": dict(MINIMAL, GLIJ_KRUIP="1", WR_ZETA="4.161e+08"),
    "VOMH": dict(MINIMAL, KRUIP_GLIJ="1", GLIJ_KRUIP="1", PCR="1.3329", WR_ZETA="4.161e+08"),
    # without saltation: bed shear velocity of sliding 0.203 (Owen) or 0.35 m/s, roughness 0.1 or 0.007 mm
    "ZS1": _ROUGH_NB, "ZS2": dict(_ROUGH_NB, WR_UB="0.35"), "ZS3": dict(_ROUGH_NB, MOD_Z0="0.007"),
    "ZS4": dict(_ROUGH_NB, MOD_Z0="0.007", WR_UB="0.35"), "ZS5": dict(_ROUGH_NB, MOD_Z0="0.007", WR_UB="0.35", GLIJ_KRUIP="1"),
})
# --- Release 1.2: height of the wind acceleration (two-hour runs, TEIND=7200; window 90-120 min). Starting from OLPJ, the
# acceleration acts on airborne grains only below zz mm above the local bed (ZOzz; sliding and creep distance keep it), or only
# above zz mm (ZBzz; sliding and creep distance without it). ZB20 seed 271 was stopped after 12 h of computing time.
HEIGHT_CUT = {}
for _zz in ("05", "10", "20", "40"):
    HEIGHT_CUT["ZO" + _zz] = dict(_NOCEIL, MOD_ZC=str(int(_zz)), TEIND="7200")
    HEIGHT_CUT["ZB" + _zz] = dict(_NOCEIL, MOD_ZC="-" + str(int(_zz)), MOD_FG="0", KRUIP_WIND="0", TEIND="7200")
SERIES.update(HEIGHT_CUT)
# --- Release 1.3.1: onset, size limits and local aerodynamic entrainment (all from MINIMAL, seeds 271-274).
# UBxx: onset at u* = 0.xx m/s, 30 min with a profile every 5 s. MG*: two hours with the per-process counter (GPKOL), level bed (MGV) or a sine
# imposed at 30 s (SINUS_T): wavelength 2140/n mm and amplitude a mm from BED_SINUS "n,a" (MG69, MG143, MG268: crest-to-trough 6 mm; MGH 12 mm).
# AL*: as MGV/MGH with local aerodynamic entrainment from 30 s (AERO_LOKAAL, AERO_LOK_T) at rate AERO_ZETA per m^2 per s per Pa, and its
# per-column counter (AEKOL). The counters do not change the run (bit-identical without them).
ONSET_SIZE = {f"UB{_u}": dict(MINIMAL, USTAR=f"0.{_u}", TEIND="1800", OPNAME_DT="5") for _u in ("28", "35", "42", "50")}
_SIZE = dict(MINIMAL, GPKOL="1", TEIND="7200")
ONSET_SIZE.update({"MGV": _SIZE, "MG69": dict(_SIZE, BED_SINUS="31,3", SINUS_T="30"), "MG143": dict(_SIZE, BED_SINUS="15,3", SINUS_T="30"),
                   "MG268": dict(_SIZE, BED_SINUS="8,3", SINUS_T="30"), "MGH": dict(_SIZE, BED_SINUS="15,6", SINUS_T="30")})
_AERO = dict(_SIZE, AEKOL="1", AERO_LOKAAL="1", AERO_LOK_T="30")
ONSET_SIZE.update({"ALV5": dict(_AERO, AERO_ZETA="1e5"), "ALV7": dict(_AERO, AERO_ZETA="1e7"), "ALV9": dict(_AERO, AERO_ZETA="1e9"),
                   "ALH9": dict(_AERO, AERO_ZETA="1e9", BED_SINUS="15,6", SINUS_T="30")})
SERIES.update(ONSET_SIZE)
# --- Release 1.3.2: counter runs of the size-limit section (from MINIMAL, level bed; the counters do not change the bed).
# IB: 70 min with the per-process counter (GPKOL) and the impact-by-trajectory counter (IBAAN) recorded every 5 s in 60-70 min (bed = MGV up to 70 min).
# IBZ: IB without the speed-up on trajectories (MOD_ZC=-1000). GR: 21 min with IBAAN from the start and the grain-borne momentum flux by height (TPTEL).
# WP: 70 min with TPTEL only (wind profile with grain feedback for the mature ripple; seed 271 in the article).
COUNTERS = {"IB": dict(MINIMAL, GPKOL="1", IBAAN="1", IB_T0="3600", IB_T1="4200", IB_DT="5", TEIND="4200")}
COUNTERS["IBZ"] = dict(COUNTERS["IB"], MOD_ZC="-1000")
COUNTERS["GR"] = dict(MINIMAL, IBAAN="1", IB_T0="0", IB_T1="1260", IB_DT="5", TPTEL="1", TEIND="1260")
COUNTERS["WP"] = dict(MINIMAL, TPTEL="1", TEIND="4200")
SERIES.update(COUNTERS)
NEAR_BED = ("TK2", "OAL", "OKT", "OKA", "ONR", "OST", "OEK", "OUA", "OGL", "OLW0", "OLPJ", "OLP0", "OPS", "OPG", "OPK", "OWK0",
            "VKG", "VGK", "VOM", "VKGH", "VGKH", "VOMH", "ZS1", "ZS2", "ZS3", "ZS4", "ZS5") + tuple(HEIGHT_CUT) + tuple(ONSET_SIZE) + tuple(COUNTERS)

SEEDS = (271, 272, 273, 274)
