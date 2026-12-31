"""Stand-in for ``weathernext``, ``xarray_jax`` and the parts of ``jax`` and ``haiku`` that the script uses
(interfaces as in weathernext/utils/rollout.py, data_utils.py and weathernext2/fgn.py)."""
import functools
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import xarray as xr

from . import install_modules

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
STATIC = ("geopotential_at_surface", "land_sea_mask")
DERIVED = ("year_progress_sin", "year_progress_cos", "day_progress_sin", "day_progress_cos")
PREDICTED = ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "sea_surface_temperature",
             "geopotential", "u_component_of_wind", "v_component_of_wind")
# Added to every field: times the number in the weights file and times the number folded into the random key.
WEIGHTS_OFFSET, KEY_OFFSET = 10.0, 0.25


@dataclass
class Task:
    input_variables: tuple = PREDICTED + DERIVED + STATIC
    target_variables: tuple = PREDICTED + ("total_precipitation_6hr",)
    forcing_variables: tuple = DERIVED
    pressure_levels: tuple = LEVELS


@dataclass
class Log:
    config_name: str = None
    weights: str = None                          # content of the weights file
    key: tuple = None                            # random key given to the rollout
    inputs: xr.Dataset = None
    forcings: xr.Dataset = None
    predictor: dict = field(default_factory=dict)


# jax and haiku: a key is the tuple of the operations that made it ==========================================

class Array:
    """``jax.Array``: scipy looks for it when jax is loaded."""


class _Device:
    device_kind = "stand-in"

    @staticmethod
    def memory_stats():
        return {"bytes_limit": 80 * 2 ** 30}


def transform(function):
    """``hk.transform``: the parameters and the key given to ``apply`` are available inside ``function``."""
    def apply(params, rng, *args):
        transform.context = SimpleNamespace(params=params, rng=rng)
        return function(*args)
    return SimpleNamespace(apply=apply)


# weathernext ============================================================================================

def add_derived_vars(data):
    """Progress of the day and of the year from the ``datetime`` coordinate, added in place."""
    seconds = data.coords["datetime"].values.astype("datetime64[s]").astype("i8")
    year = 2 * np.pi * np.mod(seconds / 86400 / 365.24219, 1.0)
    day = 2 * np.pi * np.mod(seconds[..., None] / 86400 + data.lon.values / 360, 1.0)
    batch = ("batch",) if "batch" in data.dims else ()
    if not batch:
        year, day = year[0], day[0]              # datetime has a batch dimension also when no variable has it
    for name, wave in (("sin", np.sin), ("cos", np.cos)):
        data[f"year_progress_{name}"] = ((*batch, "time"), wave(year).astype("f4"))
        data[f"day_progress_{name}"] = ((*batch, "time", "lon"), wave(day).astype("f4"))


@dataclass(frozen=True)
class CheckPoint:
    params: dict


@dataclass
class PredictorConfig:
    task: Task
    predictor_constructor: object
    predictor_kwargs: dict
    predictor_wrappers: list


def construct_predictor(config):
    predictor = config.predictor_constructor(**config.predictor_kwargs)
    for wrapper in config.predictor_wrappers:
        predictor = wrapper["constructor"](predictor, **wrapper.get("kwargs", {}))
    return predictor


def _training_ensemble(predictor):
    raise AssertionError("the training ensemble must not wrap the predictor")


def _predictor(noisy_function_kwargs):
    options = noisy_function_kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
    if options["attention_type"] == "splash":
        raise NotImplementedError("splash attention runs on TPU only")

    def predict(inputs, targets_template, forcings):
        context = transform.context
        hours = context.rng[-1][1] * 6           # ("step", n): the n-th step of the rollout
        change = 6.0
        if hours == 6:
            change += WEIGHTS_OFFSET * context.params["seed"] + KEY_OFFSET * dict(context.rng)["fold_in"]
        predicted = targets_template.copy()
        for name in targets_template.data_vars:
            values = (inputs[name].isel(time=-1).values + change if name in inputs
                      else np.full(targets_template[name].isel(time=0).shape, hours))
            predicted[name] = targets_template[name].copy(data=values[:, None].astype("f4"))
        return predicted

    return predict


def install(monkeypatch):
    """Replace ``jax``, ``haiku``, ``xarray_jax`` and ``weathernext``; returns the :class:`Log` of the model."""
    log = Log()

    def fiddle_config(name):
        log.config_name = name
        transformer = {"attention_type": "splash"}
        kwargs = {"noisy_function_kwargs": {"mesh_model_ctor": functools.partial(dict, transformer_kwargs=transformer)}}
        return SimpleNamespace(task=Task(), predictor_constructor=_predictor, predictor_kwargs=kwargs,
                               predictor_wrappers=[{"constructor": _training_ensemble}])

    def load(handle, cls):
        log.weights = handle.read().decode()
        return cls(params={"seed": int(log.weights)})

    def chunked_prediction_generator(predictor_fn, rng, inputs, targets_template, num_steps_per_chunk, forcings=None):
        """The predictor sees the times of the first step at every step, as in the original."""
        assert num_steps_per_chunk == 1
        log.key, log.inputs, log.forcings = rng, inputs, forcings
        history, first = inputs.time.values, targets_template.time.values[:1]
        for step in range(targets_template.sizes["time"]):
            template = targets_template.isel(time=[step]).compute()
            forcing = forcings.isel(time=[step]).compute()
            prediction = predictor_fn(
                rng=(*rng, ("step", step + 1)), inputs=inputs.assign_coords(time=history),
                targets_template=template.assign_coords(time=first), forcings=forcing.assign_coords(time=first))
            advanced = {}
            for name in inputs.data_vars:
                if "time" not in inputs[name].dims:
                    advanced[name] = inputs[name]
                    continue
                new = prediction[name] if name in prediction else forcing[name]
                if "batch" not in new.dims:
                    new = new.expand_dims(batch=1)
                new = new.transpose(*inputs[name].dims).values
                axis = inputs[name].dims.index("time")
                advanced[name] = inputs[name].copy(
                    data=np.concatenate([inputs[name].isel(time=slice(1, None)).values, new], axis=axis))
            inputs = inputs.assign(advanced)
            yield prediction.assign_coords(time=template.time)

    install_modules(monkeypatch, {
        "jax": {"Array": Array, "jit": lambda function: function, "default_backend": lambda: "gpu",
                "devices": lambda: [_Device()], "device_get": lambda value: value},
        "jax.random": {"PRNGKey": lambda seed: (("seed", seed),),
                       "fold_in": lambda key, data: (*key, ("fold_in", data))},
        "haiku": {"transform": transform},
        "xarray_jax": {"unwrap_data": lambda array: array.data},
        "weathernext.utils.checkpoint": {"load": load},
        "weathernext.utils.data_utils": {"add_derived_vars": add_derived_vars,
                                         "_DERIVED_VARS": {"day_progress", "year_progress", *DERIVED}},
        "weathernext.utils.fiddle_config_io": {"get_fiddle_config_by_name": fiddle_config},
        "weathernext.utils.rollout": {"chunked_prediction_generator": chunked_prediction_generator},
        "weathernext.weathernext2.fgn": {"CheckPoint": CheckPoint, "PredictorConfig": PredictorConfig,
                                         "construct_predictor": construct_predictor},
    })
    return log
