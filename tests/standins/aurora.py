"""Stand-in for ``aurora`` (interface and checks as in aurora/batch.py and aurora/rollout.py) and for the few
functions of ``torch`` that the script uses, on numpy arrays."""
import contextlib
import dataclasses
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from . import install_modules

SURFACE_V1 = ("2t", "10u", "10v", "msl")
SURFACE_V1P5 = SURFACE_V1 + ("2d", "tcwv", "tcc", "100u", "100v", "sp", "lcc", "mcc", "hcc", "skt", "stl1", "swvl1",
                             "ci", "scaled_sd", "insolation")
ATMOSPHERE = ("t", "u", "v", "q", "z")
OUTPUT_ONLY_V1P5 = ("i10fg", "blh", "uvb_1h", "ssrd_1h", "ttr_1h", "scaled_tp_1h", "scaled_sf_1h")
SEED_OFFSET = 0.25                               # added to every field, times the seed, by the ensemble


@dataclass
class Log:
    model: object = None                         # the model the script created
    checkpoint: str = None
    batch: object = None                         # the initial batch, as the script built it
    seed: int | None = None
    rollout: dict = field(default_factory=dict)  # the other arguments of rollout


# torch ==================================================================================================

class Tensor(np.ndarray):
    def float(self):
        return self.astype(np.float32)

    def cpu(self):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return np.asarray(self)


def from_numpy(array):
    if not isinstance(array, np.ndarray):
        raise TypeError(f"expected np.ndarray (got {type(array).__name__})")
    if any(stride < 0 for stride in array.strides):
        raise ValueError("At least one stride in the given numpy array is negative")
    return array.view(Tensor)


class Generator:
    def __init__(self, device="cpu"):
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


# aurora =================================================================================================

@dataclass
class Metadata:
    lat: Tensor
    lon: Tensor
    time: tuple
    atmos_levels: tuple
    rollout_step: int = 0

    def __post_init__(self):
        if not (np.all(self.lat <= 90) and np.all(self.lat >= -90) and np.all(np.diff(self.lat) < 0)):
            raise ValueError("Latitudes must be strictly decreasing, in the range [-90, 90].")
        if not (np.all(self.lon >= 0) and np.all(self.lon < 360) and np.all(np.diff(self.lon) > 0)):
            raise ValueError("Longitudes must be strictly increasing, in the range [0, 360).")


@dataclass
class Batch:
    surf_vars: dict                              # (batch, time, lat, lon)
    static_vars: dict                            # (lat, lon)
    atmos_vars: dict                             # (batch, time, level, lat, lon)
    metadata: Metadata

    def __post_init__(self):
        meta = self.metadata
        grid = (len(meta.lat), len(meta.lon))
        history = next(iter(self.surf_vars.values())).shape[1]
        expected = [(self.surf_vars, (len(meta.time), history, *grid)), (self.static_vars, grid),
                    (self.atmos_vars, (len(meta.time), history, len(meta.atmos_levels), *grid))]
        for variables, shape in expected:
            for name, values in variables.items():
                if not isinstance(values, Tensor) or values.shape != shape:
                    raise ValueError(f"'{name}': expected a tensor of shape {shape}, got {values.shape}")

    def crop(self, patch_size):
        """A grid with one latitude too many (the south pole) loses it."""
        extra = len(self.metadata.lat) % patch_size
        if extra > 1 or len(self.metadata.lon) % patch_size:
            raise ValueError("The grid does not fit the patch size.")
        if not extra:
            return self
        cut = lambda variables: {name: values[..., :-1, :] for name, values in variables.items()}   # noqa: E731
        return Batch(cut(self.surf_vars), cut(self.static_vars), cut(self.atmos_vars),
                     dataclasses.replace(self.metadata, lat=self.metadata.lat[:-1]))


class Aurora:
    log = None                                   # set by install
    surf_vars, output_only = SURFACE_V1, ()
    patch_size, timestep_hours = 4, 6
    variable_lead_time = False

    class backbone:
        stochastic = False

    def __init__(self, use_lora=True):
        self.use_lora = use_lora
        self.log.model = self

    def load_checkpoint_local(self, path, strict=True):
        self.log.checkpoint = path

    def load_checkpoint(self, *args, **kwargs):
        raise AssertionError("the script tried to download a checkpoint")

    def eval(self):
        return self

    def to(self, device):
        return self

    def forward(self, batch, origin, lead, generator=None):
        """Prediction ``lead`` hours after the last time of ``batch``; ``origin``: hours already forecast."""
        if set(batch.surf_vars) != set(self.surf_vars) or set(batch.atmos_vars) != set(ATMOSPHERE):
            raise ValueError(f"wrong variables: {sorted(batch.surf_vars)}, {sorted(batch.atmos_vars)}")
        if set(batch.static_vars) != {"z", "lsm", "slt"}:
            raise ValueError(f"wrong static variables: {sorted(batch.static_vars)}")
        change = lead
        if self.backbone.stochastic and origin == 0:
            change += SEED_OFFSET * generator.seed
        surface = {name: values[:, -1:] + np.float32(change) for name, values in batch.surf_vars.items()}
        like = surface["2t"]
        surface.update({name: np.full_like(like, origin + lead) for name in self.output_only})
        return Batch(surface, batch.static_vars,
                     {name: values[:, -1:] + np.float32(change) for name, values in batch.atmos_vars.items()},
                     dataclasses.replace(batch.metadata, rollout_step=batch.metadata.rollout_step + 1,
                                         time=tuple(t + timedelta(hours=lead) for t in batch.metadata.time)))


class AuroraPretrained(Aurora):
    pass


class AuroraV1p5(Aurora):
    surf_vars, output_only = SURFACE_V1P5, OUTPUT_ONLY_V1P5
    variable_lead_time = True


class AuroraV1p5Ensemble(AuroraV1p5):
    class backbone:
        stochastic = True


def rollout(model, batch, steps, fine_lead_times=None, generator=None):
    """As the original: with ``fine_lead_times`` every step gives one prediction per lead time, all from the
    same input; the last one must be the model step and is the next input."""
    model.log.batch = batch
    model.log.seed = getattr(generator, "seed", None)
    model.log.rollout = {"steps": steps, "fine_lead_times": fine_lead_times}
    if fine_lead_times is not None and not model.variable_lead_time:
        raise ValueError("`fine_lead_times` requires `model.variable_lead_time=True`.")
    leads = fine_lead_times or [model.timestep_hours]
    if leads[-1] != model.timestep_hours:
        raise ValueError("The last entry in `fine_lead_times` must equal the model's base time-step.")
    batch = batch.crop(model.patch_size)
    for step in range(steps):
        for lead in leads:
            prediction = model.forward(batch, step * model.timestep_hours, lead, generator)
            yield prediction
        advance = lambda old, new: {name: np.concatenate([old[name][:, 1:], new[name]], axis=1).view(Tensor)  # noqa: E731
                                    for name in old}
        batch = dataclasses.replace(prediction, surf_vars=advance(batch.surf_vars, prediction.surf_vars),
                                    atmos_vars=advance(batch.atmos_vars, prediction.atmos_vars))


def insolation(dates, lat, lon, enforce_2d=False):
    """Not a radiation: the hour of the day, the same everywhere."""
    return np.stack([np.full((len(lat), len(lon)), float(date.hour)) for date in dates])


def install(monkeypatch):
    """Replace ``torch`` and ``aurora``; returns the :class:`Log` of the model."""
    log = Log()
    classes = {cls.__name__: type(cls.__name__, (cls,), {"log": log})
               for cls in (Aurora, AuroraPretrained, AuroraV1p5, AuroraV1p5Ensemble)}
    install_modules(monkeypatch, {
        "torch": {"Tensor": Tensor, "from_numpy": from_numpy, "Generator": Generator,
                  "inference_mode": contextlib.nullcontext},
        "torch.cuda": {"is_available": lambda: False},
        "aurora": {**classes, "Batch": Batch, "Metadata": Metadata, "rollout": rollout},
        "aurora.insolation": {"insolation": insolation},
    })
    return log
