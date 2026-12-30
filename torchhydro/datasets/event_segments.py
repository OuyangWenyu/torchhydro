"""Independent, daily flood segments for native sequence training."""

from dataclasses import dataclass
import hashlib
import json
from math import ceil
from operator import index
from typing import Mapping

import numpy as np
import xarray as xr

from torchhydro.datasets.data_sets import BaseDataset


@dataclass(frozen=True)
class EventSamplePlan:
    """The packed training series and legal input offsets in loader order."""

    data: xr.Dataset
    starts: tuple[int, ...]
    observed_windows: int
    optimizer_steps: int
    index_digest: str
    settings: tuple

    @property
    def windows(self):
        return len(self.starts)

    @property
    def augmented_windows(self):
        return self.windows - self.observed_windows


@dataclass(frozen=True)
class EventData:
    """In-memory inputs kept outside serializable trainer configuration.

    Use a continuous observed test series and optionally a separate validation
    series. An evaluation-only run can omit the training plan entirely.
    """

    test: xr.Dataset
    train: EventSamplePlan | None = None
    attributes: xr.Dataset | None = None
    valid: xr.Dataset | None = None


def _event_warmup(training):
    warmup = index(training["warmup_length"])
    if warmup != 0:
        raise ValueError("Event segments require warmup_length=0")
    return warmup


def _settings(cfgs):
    data, training = cfgs["data_cfgs"], cfgs["training_cfgs"]
    warmup = _event_warmup(training)
    if len(data["object_ids"]) != 1:
        raise ValueError("Event segments require one basin")
    if data["min_time_unit"] != "D" or data["min_time_interval"] != 1:
        raise ValueError("Event segments require daily data")
    if (
        data.get("sampler") is not None
        or training["variable_length_cfgs"]["use_variable_length"]
    ):
        raise ValueError("Use fixed event windows and the default shuffled loader")
    if data["stat_dict_file"] is not None:
        raise ValueError("Fit event scalers on the selected training data")
    length = index(training["hindcast_length"]) + index(training["forecast_length"])
    batch_size = index(training["batch_size"])
    epochs = index(training["epochs"]) - index(training["start_epoch"]) + 1
    if min(length, batch_size, epochs) < 1:
        raise ValueError("Invalid event window, batch size or epoch range")
    return (
        length,
        batch_size,
        epochs,
        warmup,
        data["object_ids"][0],
        tuple(data["t_range_train"]),
        tuple(data["relevant_cols"]),
        tuple(data["target_cols"]),
        tuple(data["t_range_valid"] or ()),
        tuple(data["t_range_test"]),
    )


def _series(data, cfgs, label):
    """Accept aligned daily depth data. Never align different basins implicitly."""
    basin = cfgs["object_ids"]
    if data.basin.values.tolist() != basin:
        raise ValueError(f"{label}: expected basin {basin}")
    dates = data.time.values
    if not np.issubdtype(dates.dtype, np.datetime64) or not len(dates):
        raise ValueError(f"{label}: expected daily timestamps")
    days = dates.astype("datetime64[D]")
    if (
        not np.array_equal(dates, days)
        or not (np.diff(days) == np.timedelta64(1, "D")).all()
    ):
        raise ValueError(f"{label}: expected consecutive daily timestamps")
    columns = [*cfgs["relevant_cols"], *cfgs["target_cols"]]
    for name in columns:
        field = data[name]
        if set(field.dims) != {"basin", "time"} or field.attrs.get("units") != "mm/day":
            raise ValueError(f"{label}: {name} must be basin/time data in mm/day")
        if not np.isfinite(field.values).all() or (field.values < 0).any():
            raise ValueError(f"{label}: missing or negative {name}")
    return data[columns]


def plan_event_samples(
    cfgs: dict,
    observed: Mapping[str, xr.Dataset],
    *,
    augmented: Mapping[tuple[str, str], xr.Dataset] | None = None,
    observed_repeats: int = 1,
) -> EventSamplePlan:
    """Plan observed, mixed or repeated observations for a single basin.

    Each observed key is an event ID. Each augmented key is a pair of
    (source event ID, scenario ID). Supply the actual rainfall and target
    runoff in each dataset. Repeats duplicate the entire observed sequence
    in mapping order. No sample may cross a segment boundary. Configured
    periods include the first day and exclude the stop date. Use zero warmup.
    """
    settings = _settings(cfgs)
    length, batch_size, epochs = settings[:3]
    data_cfgs = cfgs["data_cfgs"]
    first, stop = np.asarray(data_cfgs["t_range_train"], dtype="datetime64[D]")
    held_out = [
        np.asarray(data_cfgs[key], dtype="datetime64[D]")
        for key in ("t_range_valid", "t_range_test")
        if data_cfgs[key] is not None
    ]
    repeats = index(observed_repeats)
    if not observed or repeats < 1 or (augmented and repeats != 1):
        raise ValueError(
            "Choose observed events with either scenarios or positive repeats"
        )
    sources = {}
    for key, series in observed.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a nonempty source event ID")
        source = _series(series, data_cfgs, key)
        days = source.time.values
        if days[0] < first or days[-1] >= stop:
            raise ValueError(f"{key}: outside the training period")
        if any(days[0] < end and days[-1] >= start for start, end in held_out):
            raise ValueError(f"{key}: training event overlaps held-out dates")
        if len(days) < length:
            raise ValueError(f"{key}: event shorter than one training window")
        sources[key] = source

    segments = [
        (key, "", repeat, source)
        for repeat in range(repeats)
        for key, source in sources.items()
    ]
    seen = set()
    for (key, scenario), series in (augmented or {}).items():
        if key not in sources:
            raise ValueError(f"{key}: not a selected observed event")
        if not isinstance(scenario, str) or not scenario or scenario in seen:
            raise ValueError(f"Missing or duplicate scenario ID: {scenario}")
        seen.add(scenario)
        synthetic = _series(series, data_cfgs, scenario)
        if not np.array_equal(synthetic.time.values, sources[key].time.values):
            raise ValueError(f"{scenario}: dates differ from source {key}")
        segments.append((key, scenario, 0, synthetic))

    blocks, starts, manifest = [], [], []
    offset = observed_windows = 0
    for key, scenario, repeat, series in segments:
        size = series.sizes["time"]
        count = size - length + 1
        starts.extend(range(offset, offset + count))
        if not scenario:
            observed_windows += count
        manifest.append((key, scenario, repeat, str(series.time.values[0]), size))
        blocks.append(
            series.assign_coords(
                event_id=("time", np.repeat(key, size)),
                scenario_id=("time", np.repeat(scenario, size)),
                repeat_index=("time", np.full(size, repeat)),
            )
        )
        offset += size
    # The ordered segment boundaries and window geometry determine every start.
    index_bytes = json.dumps([settings, manifest], separators=(",", ":")).encode()
    return EventSamplePlan(
        data=xr.concat(blocks, dim="time", join="exact"),
        starts=tuple(starts),
        observed_windows=observed_windows,
        optimizer_steps=ceil(len(starts) / batch_size) * epochs,
        index_digest=hashlib.sha256(index_bytes).hexdigest(),
        settings=settings,
    )


class EventSegmentDataset(BaseDataset):
    """Use the native scaler and tensor extraction with a segment-local index."""

    def __init__(self, cfgs, is_tra_val_te, event_data: EventData):
        data_cfgs = cfgs["data_cfgs"]
        if event_data is None:
            raise ValueError("EventSegmentDataset requires event_data")
        if data_cfgs["scaler"] != "StandardScaler":
            raise ValueError("Use StandardScaler for in-memory event segments")
        self.plan = None
        if is_tra_val_te == "train":
            self.plan = event_data.train
            if self.plan is None or self.plan.settings != _settings(cfgs):
                raise ValueError("Missing or stale event sample plan")
            self.series = self.plan.data
        else:
            _event_warmup(cfgs["training_cfgs"])
            split = getattr(event_data, is_tra_val_te)
            if split is None:
                raise ValueError(f"Missing observed {is_tra_val_te} data")
            self.series = _series(split, data_cfgs, is_tra_val_te)
            first, stop = np.asarray(
                data_cfgs[f"t_range_{is_tra_val_te}"], dtype="datetime64[D]"
            )
            dates = self.series.time.values
            if dates[0] != first or dates[-1] != stop - np.timedelta64(1, "D"):
                raise ValueError(f"Observed dates differ from {is_tra_val_te} period")
        self.attributes = None
        if data_cfgs["constant_cols"]:
            attrs = event_data.attributes
            if attrs is None or attrs.basin.values.tolist() != data_cfgs["object_ids"]:
                raise ValueError("Supply static attributes for the selected basin")
            self.attributes = attrs[data_cfgs["constant_cols"]]
            for name, column in self.attributes.data_vars.items():
                if column.dims != ("basin",) or not np.isfinite(column.values).all():
                    raise ValueError(f"{name}: expected one finite value per basin")
        super().__init__(cfgs, is_tra_val_te)

    @property
    def data_source(self):
        # StandardScaler uses only the supplied arrays.
        return None

    @property
    def nt(self):
        return self.series.sizes["time"]

    def _read_xyc(self):
        x, y, c = self._to_dataarray_with_unit(
            self.series[self.data_cfgs["relevant_cols"]],
            self.series[self.data_cfgs["target_cols"]],
            self.attributes,
        )
        return {
            "relevant_cols": x.transpose("basin", "time", "variable"),
            "target_cols": y.transpose("basin", "time", "variable"),
            "constant_cols": None if c is None else c.transpose("basin", "variable"),
        }

    def _create_lookup_table(self):
        if self.plan is None:
            return super()._create_lookup_table()
        self.lookup_table = {
            i: (0, start, self.rho + self.horizon)
            for i, start in enumerate(self.plan.starts)
        }
        self.num_samples = self.plan.windows
