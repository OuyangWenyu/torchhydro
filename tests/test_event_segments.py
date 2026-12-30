"""Single-basin event training, without external datasets."""

from copy import deepcopy

import numpy as np
import pytest
import xarray as xr

from torchhydro.configs.config import default_config_file
from torchhydro.datasets.event_segments import (
    EventData,
    EventSegmentDataset,
    plan_event_samples,
)
from torchhydro.trainers.deep_hydro import DeepHydro
from torchhydro.trainers.trainer import set_random_seed


def series(first, length, factor=1):
    dates = np.datetime64(first, "D") + np.arange(length)
    values = factor * np.arange(1, length + 1, dtype=float)[None]
    return xr.Dataset(
        {
            "precipitation": (("basin", "time"), values, {"units": "mm/day"}),
            "streamflow": (("basin", "time"), values / 4, {"units": "mm/day"}),
        },
        coords={"basin": ["001"], "time": dates.astype("datetime64[ns]")},
    )


@pytest.fixture
def cfg(tmp_path):
    cfg = default_config_file()
    cfg["data_cfgs"].update(
        dataset="EventSegmentDataset",
        hindcast_output_window=0,
        case_dir=str(tmp_path),
        object_ids=["001"],
        t_range_train=["2000-01-01", "2001-01-01"],
        t_range_valid=None,
        t_range_test=["2001-01-01", "2001-02-01"],
        relevant_cols=["precipitation"],
        target_cols=["streamflow"],
        constant_cols=[],
        scaler="StandardScaler",
    )
    cfg["training_cfgs"].update(
        device=[-1],
        num_workers=0,
        epochs=2,
        save_epoch=1,
        hindcast_length=10,
        forecast_length=1,
        batch_size=40,
        mixed_precision="off",
    )
    cfg["model_cfgs"].update(
        model_name="SimpleLSTM",
        model_hyperparam=dict(input_size=1, hidden_size=4, output_size=1, dr=0.0),
    )
    cfg["evaluation_cfgs"].update(
        hrwin=0,
        frwin=1,
        evaluator=dict(eval_way="once", stride=0),
        model_loader=dict(load_way="specified", test_epoch=2),
    )
    return cfg


@pytest.fixture
def observed():
    # Real dates may be out of order across independent events.
    return {
        "a": series("2000-06-01", 22),
        "b": series("2000-02-22", 14),
        "c": series("2000-03-10", 34),
    }


@pytest.fixture
def augmented(observed):
    return {
        (key, f"{key}-{i}"): series(block.time.values[0], len(block.time), factor)
        for key, block in observed.items()
        for i, factor in enumerate([0.8, 1.25])
    }


@pytest.mark.parametrize(
    "mode,real,synthetic,steps",
    [("observed", 40, 0, 2), ("mixed", 40, 80, 6), ("repeat", 120, 0, 6)],
)
def test_plan_drives_native_windows(
    cfg, observed, augmented, mode, real, synthetic, steps
):
    choices = dict(
        augmented=augmented if mode == "mixed" else None,
        observed_repeats=3 if mode == "repeat" else 1,
    )
    plan = plan_event_samples(cfg, observed, **choices)
    assert (
        plan.index_digest == plan_event_samples(cfg, observed, **choices).index_digest
    )
    assert (plan.observed_windows, plan.augmented_windows) == (real, synthetic)
    assert plan.optimizer_steps == steps
    data = EventData(train=plan, test=series("2001-01-01", 31, 500))
    train = EventSegmentDataset(cfg, "train", data)
    assert len(train) == plan.windows == real + synthetic
    for i, start in enumerate(plan.starts):
        assert train.lookup_table[i] == (0, start, 11)
        block = slice(start, start + 11)
        for name in ("event_id", "scenario_id", "repeat_index"):
            assert len(set(plan.data[name].values[block])) == 1
        x, y = train[i]
        assert x.shape == y.shape == (11, 1)
        np.testing.assert_array_equal(x.numpy(), train.x[0, block].astype("float32"))
    # Fitting sees training days only, including the selected repetitions.
    np.testing.assert_allclose(train.y.mean(), 0, atol=1e-6)
    test = EventSegmentDataset(cfg, "test", data)
    assert test.nt == 31 and test.y.mean() > 10
    np.testing.assert_equal(test.y_origin[0, :, 0], data.test.streamflow.values[0])


def test_same_dates_different_scenarios_stay_distinct(cfg, observed, augmented):
    plan = plan_event_samples(cfg, observed, augmented=augmented)
    for pos, name in ((0, ""), (70, "a-0"), (92, "a-1")):
        assert plan.data.scenario_id.values[pos] == name
        assert plan.data.time.values[pos] == np.datetime64("2000-06-01")
    assert len(set(plan.data.streamflow.values[0, [0, 70, 92]])) == 3
    reverse = dict(reversed(list(augmented.items())))
    assert (
        plan.index_digest
        != plan_event_samples(cfg, observed, augmented=reverse).index_digest
    )


@pytest.mark.parametrize(
    "issue",
    [
        "dates",
        "source",
        "duplicate",
        "repeats",
        "nan",
        "short",
        "unit",
        "gap",
        "basin",
        "outside",
        "held_out",
    ],
)
def test_reject_invalid_samples(cfg, observed, augmented, issue):
    first = ("a", "a-0")
    repeats = 1
    if issue == "dates":
        augmented[first] = series("2000-06-02", 22)
    elif issue == "source":
        del observed["a"]
    elif issue == "duplicate":
        augmented["b", "a-0"] = observed["b"]
    elif issue == "repeats":
        repeats = 2
    elif issue == "nan":
        observed["b"].streamflow.values[0, -1] = np.nan
    elif issue == "short":
        observed["a"] = series("2000-06-01", 10)
    elif issue == "unit":
        augmented[first].streamflow.attrs["units"] = "m3/s"
    elif issue == "gap":
        observed["a"] = observed["a"].drop_isel(time=3)
    elif issue == "basin":
        augmented[first] = augmented[first].assign_coords(basin=["002"])
    elif issue == "outside":
        cfg["data_cfgs"]["t_range_train"][1] = "2000-06-20"
    else:
        cfg["data_cfgs"]["t_range_valid"] = ["2000-06-22", "2000-07-01"]
    with pytest.raises(ValueError):
        plan_event_samples(cfg, observed, augmented=augmented, observed_repeats=repeats)


@pytest.mark.parametrize("split", ["valid", "test"])
def test_adjacent_half_open_ranges(cfg, split):
    # June 1 belongs only to training, June 12 only to the next split.
    cfg["data_cfgs"].update(
        t_range_train=["2000-06-01", "2000-06-12"],
        t_range_valid=["2000-05-01", "2000-06-01"],
        t_range_test=["2000-06-12", "2000-07-01"],
    )
    plan = plan_event_samples(cfg, {"a": series("2000-06-01", 11)})
    assert plan.windows == 1
    data = EventData(series("2000-06-12", 19), plan, valid=series("2000-05-01", 31))
    EventSegmentDataset(cfg, "train", data)
    evaluation = EventSegmentDataset(cfg, split, data)
    np.testing.assert_array_equal(evaluation.series.time, getattr(data, split).time)
    start, stop = cfg["data_cfgs"][f"t_range_{split}"]
    # Including the exclusive end date must not silently add another label.
    extra = series(start, evaluation.nt + 1)
    assert extra.time.values[-1] == np.datetime64(stop)
    with pytest.raises(ValueError, match="Observed dates"):
        EventSegmentDataset(cfg, split, EventData(extra, valid=extra))


def test_training_excludes_stop_even_without_a_neighboring_split(cfg):
    cfg["data_cfgs"]["t_range_train"] = ["2000-06-01", "2000-06-12"]
    with pytest.raises(ValueError, match="outside the training period"):
        plan_event_samples(cfg, {"a": series("2000-06-01", 12)})


@pytest.mark.parametrize("warmup", [1, -1])
def test_nonzero_event_warmup_rejected_before_training_and_reload(
    cfg, observed, warmup
):
    cfg["training_cfgs"]["warmup_length"] = warmup
    with pytest.raises(ValueError, match="warmup_length"):
        plan_event_samples(cfg, observed)
    with pytest.raises(ValueError, match="warmup_length"):
        EventSegmentDataset(cfg, "test", EventData(series("2001-01-01", 31)))


def test_changed_settings_require_a_new_plan(cfg, observed):
    plan = plan_event_samples(cfg, observed)
    cfg["training_cfgs"]["hindcast_length"] = 11
    with pytest.raises(ValueError, match="stale"):
        EventSegmentDataset(cfg, "train", EventData(series("2001-01-01", 31), plan))


def test_native_training_and_reload(tmp_path, cfg, observed, augmented):
    # Include a partial final batch in each epoch.
    cfg["training_cfgs"].update(batch_size=50)
    cfg["data_cfgs"]["constant_cols"] = ["area"]
    cfg["model_cfgs"]["model_hyperparam"]["input_size"] = 2
    attrs = xr.Dataset(
        {"area": ("basin", [200.0], {"units": "km2"})}, coords={"basin": ["001"]}
    )
    plan = plan_event_samples(cfg, observed, augmented=augmented)
    test = series("2001-01-01", 31)
    steps = []
    set_random_seed(42)
    model = DeepHydro(
        deepcopy(cfg),
        event_data=EventData(test, plan, attrs),
        on_optimizer_step=steps.append,
    )
    model.model_train()
    preds, _ = model.model_evaluate()
    assert plan.optimizer_steps == model.optimizer_steps == 6
    assert steps == list(range(1, 7))
    cfg["training_cfgs"]["train_mode"] = False
    cfg["model_cfgs"]["weight_path"] = str(tmp_path / "model_Ep2.pth")
    restored = DeepHydro(cfg, event_data=EventData(test, attributes=attrs))
    replay, _ = restored.model_evaluate()
    assert restored.optimizer_steps == 0
    assert len(preds.time) == len(test.time)
    np.testing.assert_array_equal(preds.time.values, test.time.values)
    np.testing.assert_array_equal(preds.streamflow.values, replay.streamflow.values)
    assert np.isfinite(preds.streamflow.values).all()
