"""The model and IC cards map every AIUQ-st code to the right source field, with the right factor.

The tables below are the expected mappings, written from the AIUQ standard (conf/AIUQ-st/v100) and the documentation
of each model and source, NOT from the cards. When a card changes, look the field up in the source named above its
table and edit the table from there: copying the card makes the test useless.

Every table is keyed by AIUQ-st short name; CODES gives the code. Scales are written as the unit conversion they
stand for. Entries whose source could not be checked are marked "unverified".
"""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "conf/cards"

HOUR = 3600.0               # s
WATER = 1000.0              # kg m-3: 1 m of water = 1000 kg m-2
G = 9.80665                 # m s-2

# ECMWF parameter database (https://codes.ecmwf.int/grib/param-db/, as shipped in ecCodes): paramId of each field.
# The names are the ecCodes cfVarName, except ci (siconc). orog (999999) exists only in AIUQ-st.
CODES = {
    "ci": 31, "sst": 34, "swvl1": 39, "swvl2": 40, "slt": 43, "z": 129, "t": 130, "u": 131, "v": 132, "q": 133,
    "sp": 134, "w": 135, "tcw": 136, "tcwv": 137, "sd": 141, "msl": 151, "sdor": 160, "slor": 163, "tcc": 164,
    "u10": 165, "v10": 166, "t2m": 167, "d2m": 168, "lsm": 172, "lcc": 186, "mcc": 187, "hcc": 188, "skt": 235,
    "clwc": 246, "ciwc": 247, "u100": 228246, "v100": 228247, "sot": 260360, "orog": 999999,
    "h1012": 140114, "h1214": 140115, "h1417": 140116, "h1721": 140117, "h2125": 140118, "h2530": 140119,
    "wmb": 140219, "swh": 140229, "mwd": 140230, "mwp": 140232, "cdww": 140233,
    # output-only fields (outputs.yml)
    "stl1": 139, "stl2": 170, "cp": 143, "sf": 144, "blh": 159, "ssrd": 169, "strd": 175, "ro": 205, "tp": 228,
    "i10fg": 228029, "avg_sduvrf": 235027, "avg_tsrwe": 235031, "avg_sdswrf": 235035, "avg_tnlwrf": 235040,
    "avg_ie": 235043, "avg_tprate": 235055, "fscov": 260289,
}

WAVE_BANDS = ("h1012", "h1214", "h1417", "h1721", "h2125", "h2530")

# ------------------------------------------------------------------------------------------------- models

# Model -> {"variables": {short name: model name}, "outputs": {short name: model name or its full entry}}.
MODELS = {
    # Model cards, notebooks and training/inference configs of ecmwf/aifs-single-1.1, aifs-ens-1.0 and aifs-ens-2.0 on
    # Hugging Face. They use the ECMWF short names; the notebooks rename vsw/sot of soil layers 1 and 2 to swvl1/2 and
    # stl1/2, inference.yaml maps snowc to fscov, and 'z' is also the surface geopotential.
    # Unverified: the units (hence no scale) of cp, sf, ro and snowc in the checkpoints. The cards say that the 1.x
    # models give precipitation in m, and list cp, sf and runoff in kg m-2 as products.
    "aifs": {
        "variables": {
            "z": "z", "t": "t", "u": "u", "v": "v", "w": "w", "q": "q", "orog": "z",
            "sp": "sp", "msl": "msl", "skt": "skt", "t2m": "2t", "d2m": "2d", "u10": "10u", "v10": "10v",
            "tcw": "tcw", "sd": "sd", "swvl1": "swvl1", "swvl2": "swvl2", "sot": "sot",
            "lsm": "lsm", "sdor": "sdor", "slor": "slor",
            "wmb": "wmb", "swh": "swh", "mwd": "mwd", "mwp": "mwp", "cdww": "cdww",
            "h1012": "h1012", "h1214": "h1214", "h1417": "h1417", "h1721": "h1721", "h2125": "h2125",
            "h2530": "h2530",
        },
        "outputs": {
            "u100": "100u", "v100": "100v", "tcc": "tcc", "hcc": "hcc", "mcc": "mcc", "lcc": "lcc",
            "tp": "tp", "cp": "cp", "sf": "sf", "ro": "ro", "ssrd": "ssrd", "strd": "strd",
            "stl1": "stl1", "stl2": "stl2", "fscov": "snowc",
        },
    },
    # microsoft/aurora: docs/models.md (variable lists), docs/example_v1p5.ipynb (ERA5 name -> Aurora name),
    # aurora/normalisation.py. The '_1h' fields are hourly totals. Their units are not documented: J m-2 and m of
    # water follow from the normalisation means (ttr_1h: -8.14e5 / 3600 s = -226 W m-2, the outgoing long-wave
    # radiation; scaled_tp_1h: mean of ln(1 + tp / 1e-3) = 0.07, i.e. about 0.1 mm in an hour if tp is in m).
    # The standard wants W m-2 (J m-2 over 3600 s) and kg m-2 s-1 (m of water x 1000 kg m-3 over 3600 s).
    # sot -> stl1: Aurora takes the first soil layer only.
    "ms-aurora": {
        "variables": {
            "z": "z", "t": "t", "u": "u", "v": "v", "q": "q", "orog": "z", "lsm": "lsm", "slt": "slt",
            "t2m": "2t", "d2m": "2d", "u10": "10u", "v10": "10v", "u100": "100u", "v100": "100v",
            "msl": "msl", "sp": "sp", "tcwv": "tcwv", "tcc": "tcc", "lcc": "lcc", "mcc": "mcc", "hcc": "hcc",
            "skt": "skt", "sot": "stl1", "swvl1": "swvl1", "ci": "ci", "sd": "scaled_sd",
        },
        "outputs": {
            "stl1": "stl1", "i10fg": "i10fg", "blh": "blh",
            "avg_sduvrf": {"name": "uvb_1h", "scale": 1 / HOUR},
            "avg_sdswrf": {"name": "ssrd_1h", "scale": 1 / HOUR},
            "avg_tnlwrf": {"name": "ttr_1h", "scale": 1 / HOUR},
            "avg_tprate": {"name": "scaled_tp_1h", "scale": WATER / HOUR},
            "avg_tsrwe": {"name": "scaled_sf_1h", "scale": WATER / HOUR},
        },
    },
    # neuralgcm: docs/legacy/data_preparation.ipynb (inputs and forcings, SI units), docs/neuralgcm_datasets.ipynb
    # (precipitation_cumulative_mean: metres since the start of the run), neuralgcm/legacy/diagnostics.py
    # (evaporation: a rate in kg m-2 s-1).
    "neuralgcm": {
        "variables": {
            "z": "geopotential", "t": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind",
            "q": "specific_humidity", "clwc": "specific_cloud_liquid_water_content",
            "ciwc": "specific_cloud_ice_water_content", "sst": "sea_surface_temperature", "ci": "sea_ice_cover",
        },
        "outputs": {
            "tp": {"name": "precipitation_cumulative_mean", "deaccumulate": True},
            "avg_ie": "evaporation",
        },
    },
    # weathernext v0.3.0: weathernext/weathernext2/configs/WeatherNext2.json and weathernext/utils/variables.py, which
    # use the ERA5 names. total_precipitation_6hr is in m: its mean in that config is 5.9e-4, i.e. 2.4 mm per day.
    "weathernext": {
        "variables": {
            "z": "geopotential", "t": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind",
            "w": "vertical_velocity", "q": "specific_humidity", "t2m": "2m_temperature",
            "msl": "mean_sea_level_pressure", "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
            "u100": "100m_u_component_of_wind", "v100": "100m_v_component_of_wind",
            "sst": "sea_surface_temperature", "orog": "geopotential_at_surface", "lsm": "land_sea_mask",
        },
        "outputs": {"tp": "total_precipitation_6hr"},
    },
}

# ------------------------------------------------------------------------------------------------- initial conditions


def analysis(param, levtype="sfc", **more):
    return {"param": param, "levtype": levtype, **more}


def fesom(param, collection="sfc", **more):
    return {"param": param, "collection": collection, **more}


# IC source -> {short name: source name, or the entry without 'name' where the card's name is the short name}.
ICS = {
    # Attributes (short_name, long_name, units) of the ARCO ERA5 zarr store itself:
    # gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 (.zmetadata). The store has no
    # 'soil_temperature': download_era5.py reads soil_temperature_level_1 and _2 instead (test_download_era5.py).
    # ERA5 does not archive the wave heights per period band.
    "era5": {
        "ci": "sea_ice_cover", "sst": "sea_surface_temperature",
        "swvl1": "volumetric_soil_water_layer_1", "swvl2": "volumetric_soil_water_layer_2", "sot": "soil_temperature",
        "z": "geopotential", "t": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind",
        "q": "specific_humidity", "w": "vertical_velocity",
        "clwc": "specific_cloud_liquid_water_content", "ciwc": "specific_cloud_ice_water_content",
        "sp": "surface_pressure", "msl": "mean_sea_level_pressure", "skt": "skin_temperature",
        "tcw": "total_column_water", "tcwv": "total_column_water_vapour", "sd": "snow_depth",
        "tcc": "total_cloud_cover", "lcc": "low_cloud_cover", "mcc": "medium_cloud_cover", "hcc": "high_cloud_cover",
        "t2m": "2m_temperature", "d2m": "2m_dewpoint_temperature",
        "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
        "u100": "100m_u_component_of_wind", "v100": "100m_v_component_of_wind",
        "wmb": "model_bathymetry", "swh": "significant_height_of_combined_wind_waves_and_swell",
        "mwd": "mean_wave_direction", "mwp": "mean_wave_period", "cdww": "coefficient_of_drag_with_waves",
        **{band: {"derived": "wave_period_bands"} for band in WAVE_BANDS},
    },
    # Index files of ECMWF Open Data (https://data.ecmwf.int/forecasts, ifs/0p25, step 0 of oper and wave): param,
    # levtype and soil level of every published field. There is no sst or sea-ice cover (hence derived).
    "ecmwf-an": {
        "z": analysis("z", "pl"), "t": analysis("t", "pl"), "u": analysis("u", "pl"), "v": analysis("v", "pl"),
        "q": analysis("q", "pl"), "w": analysis("w", "pl"),
        "swvl1": analysis("vsw", "sol", soil_level=1), "swvl2": analysis("vsw", "sol", soil_level=2),
        "sot": analysis("sot", "sol"),
        "sp": analysis("sp"), "msl": analysis("msl"), "skt": analysis("skt"), "sd": analysis("sd"),
        "tcw": analysis("tcw"), "tcwv": analysis("tcwv"),
        "tcc": analysis("tcc"), "lcc": analysis("lcc"), "mcc": analysis("mcc"), "hcc": analysis("hcc"),
        "t2m": analysis("2t"), "d2m": analysis("2d"), "u10": analysis("10u"), "v10": analysis("10v"),
        "u100": analysis("100u"), "v100": analysis("100v"),
        "wmb": analysis("wmb", stream="wave"), "swh": analysis("swh", stream="wave"),
        "mwd": analysis("mwd", stream="wave"), "mwp": analysis("mwp", stream="wave"),
        "cdww": analysis("cdww", stream="wave"),
        **{band: analysis(band, stream="wave") for band in WAVE_BANDS},
        "sst": {"derived": True}, "ci": {"derived": True},
    },
    # MARS returns GRIB, read with cfgrib: the names are the ecCodes cfVarName of each paramId (31 is siconc). Soil
    # moisture is vsw, paramId 260199, on soil layers 1 and 2.
    # Unverified: that class=ed archives each of these fields (the MARS catalogue needs an account).
    "eerie": {
        **{name: {"name": name, "levtype": "pl"} for name in ("z", "t", "u", "v", "q", "w")},
        **{name: {"name": name, "levtype": "sfc"}
           for name in ("sst", "sp", "msl", "skt", "sd", "tcw", "tcwv", "tcc", "lcc", "mcc", "hcc", "t2m", "d2m",
                        "u10", "v10")},
        "ci": {"name": "siconc", "levtype": "sfc"},
        "sot": {"name": "sot", "levtype": "sol"},
        "swvl1": {"levtype": "sol", "mars_param": 260199, "soil_level": 1},
        "swvl2": {"levtype": "sol", "mars_param": 260199, "soil_level": 2},
    },
    # Metadata (paramId, name, units) of the collections at https://km-scale-cloud.dkrz.de/datasets,
    # ifs-fesom2-sr.hist-1950.v20240304.<collection>/kerchunk/.zmetadata; collections in OTHER_SOURCES.
    "eerie-fesom": {
        "z": fesom("z", "pl"), "t": fesom("t", "pl"), "u": fesom("u", "pl"), "v": fesom("v", "pl"),
        "q": fesom("q", "pl"), "w": fesom("w", "pl"),
        "swvl1": fesom("vsw", "soil", soil_level=1), "swvl2": fesom("vsw", "soil", soil_level=2),
        "sot": fesom("sot", "soil"),
        "ci": fesom("ci"), "sst": fesom("sst"), "sp": fesom("sp"), "msl": fesom("msl"), "skt": fesom("skt"),
        "sd": fesom("sd"), "tcw": fesom("tcw"), "tcwv": fesom("tcwv"),
        "tcc": fesom("tcc"), "lcc": fesom("lcc"), "mcc": fesom("mcc"), "hcc": fesom("hcc"),
        "t2m": fesom("2t"), "d2m": fesom("2d"), "u10": fesom("10u"), "v10": fesom("10v"),
    },
    # CMIP6 data request (https://github.com/PCMDI/cmip6-cmor-tables): table, name and units of each variable.
    # land_only: the cell_methods are "mean where land". fraction: % in the data request, a fraction in the standard.
    # Unverified: that EC-Earth3 stores siconca as a fraction already (the script detects it), and that swvl2 may take
    # the top 10 cm of soil too (an approximation: no deeper layer is published).
    "ec-earth3": {
        "z": {"profile": {"instant": ["6hrPlevPt", "zg"], "daily": ["Eday", "zg"]}, "scale": G},      # height, m
        "t": {"profile": {"instant": ["6hrPlevPt", "ta"], "daily": ["Eday", "ta"]}},
        "u": {"profile": {"instant": ["6hrPlevPt", "ua"], "daily": ["Eday", "ua"]}},
        "v": {"profile": {"instant": ["6hrPlevPt", "va"], "daily": ["Eday", "va"]}},
        "q": {"profile": {"instant": ["6hrPlevPt", "hus"], "daily": ["Eday", "hus"]}},
        "w": {"profile": {"instant": ["6hrPlev", "wap"], "daily": ["Eday", "wap"]}},
        "msl": {"field": ["6hrPlevPt", "psl"]},
        "u10": {"field": ["3hr", "uas"]}, "v10": {"field": ["3hr", "vas"]}, "t2m": {"field": ["3hr", "tas"]},
        "u100": {"field": ["6hrPlev", "ua100m"]}, "v100": {"field": ["6hrPlev", "va100m"]},
        "tcc": {"field": ["day", "clt"], "scale": 1 / 100},                                         # %
        "sd": {"field": ["day", "snw"], "scale": 1 / WATER, "land_only": True},             # kg m-2 -> m
        "swvl1": {"field": ["day", "mrsos"], "scale": 1 / (WATER * 0.1), "land_only": True},   # in the upper 0.1 m
        "swvl2": {"field": ["day", "mrsos"], "scale": 1 / (WATER * 0.1), "land_only": True},
        "ci": {"field": ["SIday", "siconca"], "fraction": True},                                    # %
        **{name: {"derived": True} for name in ("sst", "sp", "tcw", "tcwv", "d2m", "lcc", "mcc", "hcc", "skt", "sot")},
    },
    # Files made for AIUQ. The climatology is written by runscripts/build_climatology.py under the standard names.
    # Unverified: the static file (AIUQ-static.nc) is only in the support folder; the names are the ECMWF ones, with
    # the orography stored as the surface geopotential 'z'.
    "climatology": {"u100": "u100", "v100": "v100", "clwc": "clwc", "ciwc": "ciwc"},
    "static": {"slt": "slt", "sdor": "sdor", "slor": "slor", "lsm": "lsm", "orog": "z"},
}

# Source names that the cards hold outside 'variables': (card, path in the card) -> expected value.
OTHER_SOURCES = {
    # ARCO ERA5 long names: each partition height goes with the mean period of the same partition.
    ("era5", "auxiliary.wave_partitions"): [
        ["significant_height_of_wind_waves", "mean_period_of_wind_waves"],
        ["significant_wave_height_of_first_swell_partition", "mean_wave_period_of_first_swell_partition"],
        ["significant_wave_height_of_second_swell_partition", "mean_wave_period_of_second_swell_partition"],
        ["significant_wave_height_of_third_swell_partition", "mean_wave_period_of_third_swell_partition"]],
    ("ecmwf-an", "auxiliary.sfc"): ["lsm", "sithick"],
    ("eerie-fesom", "collections"): {"pl": "atmos.gr025.3D_6hourly", "sfc": "atmos.gr025.2D_6hourly_instant",
                                     "soil": "land.gr025.3D_6hourly"},
    ("eerie-fesom", "static_fields.variables"): {"orog": "z", "lsm": "lsm"},
    ("ec-earth3", "inputs"): {"tos": ["Oday", "tos"], "huss": ["3hr", "huss"], "tslsi": ["day", "tslsi"],
                              "tas_day": ["day", "tas"], "tsl": ["6hrPlevPt", "tsl"]},
    # 'time: point' or 'time: mean' in the cell_methods of the variables used from each table.
    ("ec-earth3", "tables"): {"6hrPlevPt": "point", "3hr": "point", "6hrPlev": "mean", "Eday": "mean", "day": "mean",
                              "SIday": "mean", "Oday": "mean"},
}

# Not part of the mapping: the period of a total, free text for the output attributes (test_output_format.py).
SKIPPED = {"window"}

# ------------------------------------------------------------------------------------------------- checks


def read(path):
    return yaml.safe_load(path.read_text())


def entry(value, name=None):
    """A mapping as a dict with explicit name and scale, whatever its short form."""
    value = dict(value) if isinstance(value, dict) else {"name": value}
    value = {key: item for key, item in value.items() if key not in SKIPPED}
    value.setdefault("name", name)
    value["scale"] = pytest.approx(float(value.get("scale", 1.0)), rel=1e-6)
    return value


def check(card_block, expected):
    """Same codes, and for each the same source and scale."""
    card_block = card_block or {}
    short = {code: name for name, code in CODES.items()}
    assert {short.get(code, code) for code in card_block} == set(expected)
    wrong = {}
    for name, value in expected.items():
        want = entry(value, name)
        got = entry(card_block[CODES[name]])
        got["scale"] = got["scale"].expected                    # approx on one side only
        if got != want:
            wrong[name] = f"card {got}, expected {want}"
    assert not wrong, wrong


def test_codes_are_those_of_the_standard():
    standard = {}
    for name in ("variables", "outputs"):
        standard.update({spec["short_name"]: code
                         for code, spec in read(ROOT / f"conf/AIUQ-st/v100/{name}.yml")["data"].items()})
    assert standard == CODES


def test_every_card_has_an_expected_mapping():
    assert {p.name.removesuffix("_card.yml") for p in (CARDS / "models").glob("*.yml")} == set(MODELS)
    assert {p.name.removesuffix("_card.yml") for p in (CARDS / "ics").glob("*.yml")} == set(ICS)


@pytest.mark.parametrize("block", ["variables", "outputs"])
@pytest.mark.parametrize("model", MODELS)
def test_model_card(model, block):
    check(read(CARDS / f"models/{model}_card.yml")[block], MODELS[model][block])


@pytest.mark.parametrize("ic", ICS)
def test_ic_card(ic):
    check(read(CARDS / f"ics/{ic}_card.yml")["variables"], ICS[ic])


@pytest.mark.parametrize("ic, path", OTHER_SOURCES, ids=lambda value: value)
def test_other_sources_of_ic_card(ic, path):
    value = read(CARDS / f"ics/{ic}_card.yml")
    for key in path.split("."):
        value = value[key]
    assert value == OTHER_SOURCES[ic, path]
