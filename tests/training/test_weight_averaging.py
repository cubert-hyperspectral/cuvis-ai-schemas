"""Tests for the weight-averaging block of a training config's callbacks."""

import json

import pytest
from pydantic import ValidationError

from cuvis_ai_schemas.training import (
    CallbacksConfig,
    DataConfig,
    EMAWeightAveragingConfig,
    TrainingConfig,
    TrainRunConfig,
)


def test_defaults():
    block = EMAWeightAveragingConfig()
    assert block.decay == 0.999
    assert block.update_every_n_steps == 1
    assert block.update_starting_at_step is None
    assert block.update_starting_at_epoch is None
    assert block.decay_warmup_tau == 0.0
    assert block.evaluate_with == "averaged"


def test_rfdetr_style_block():
    block = EMAWeightAveragingConfig(decay=0.993, decay_warmup_tau=100, update_starting_at_epoch=0)
    assert (block.decay, block.decay_warmup_tau, block.update_starting_at_epoch) == (
        0.993,
        100.0,
        0,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decay", 0.0),
        ("decay", 1.01),
        ("decay_warmup_tau", -1.0),
        ("decay_warmup_tau", float("inf")),
        ("decay_warmup_tau", float("nan")),
        ("update_every_n_steps", -1),
        ("update_starting_at_step", -1),
        ("update_starting_at_epoch", -1),
        ("evaluate_with", "best"),
    ],
)
def test_out_of_range_values_are_refused(field, value):
    with pytest.raises(ValidationError):
        EMAWeightAveragingConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decay", True),
        ("decay_warmup_tau", True),
    ],
)
def test_bool_values_are_refused(field, value):
    with pytest.raises(ValidationError):
        EMAWeightAveragingConfig(**{field: value})


def test_plain_ints_still_load_as_floats():
    block = EMAWeightAveragingConfig(decay_warmup_tau=2000, decay=1)
    assert (block.decay_warmup_tau, block.decay) == (2000.0, 1.0)
    assert isinstance(block.decay_warmup_tau, float)
    assert isinstance(block.decay, float)


def test_unknown_keys_are_refused():
    with pytest.raises(ValidationError):
        EMAWeightAveragingConfig.from_dict({"decay": 0.99, "momentum": 0.9})


def test_update_every_n_steps_zero_means_epoch_only_averaging():
    """0 disables step updates, as in Lightning; an epoch target still allows updates."""
    block = EMAWeightAveragingConfig(update_every_n_steps=0, update_starting_at_epoch=0)
    assert block.update_every_n_steps == 0


def test_a_config_that_never_updates_is_refused():
    """update_every_n_steps=0 with no epoch-end target would never update."""
    with pytest.raises(ValidationError):
        EMAWeightAveragingConfig(update_every_n_steps=0, update_starting_at_epoch=None)


def test_a_config_that_never_updates_is_refused_even_with_live_evaluation():
    """The validator is unconditional: it does not matter which weights are evaluated."""
    with pytest.raises(ValidationError):
        EMAWeightAveragingConfig(
            update_every_n_steps=0, update_starting_at_epoch=None, evaluate_with="live"
        )


def test_ema_weight_averaging_config_is_in_the_callbacks_block():
    config = CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig())
    assert isinstance(config.ema_weight_averaging, EMAWeightAveragingConfig)


def test_callbacks_config_without_the_block_has_none():
    config = CallbacksConfig()
    assert config.ema_weight_averaging is None


def test_a_strategy_is_registered_for_the_round_trip_properties():
    from cuvis_ai_schemas.testing import MODEL_STRATEGIES

    assert EMAWeightAveragingConfig in MODEL_STRATEGIES


def test_training_config_refuses_a_top_level_ema_key():
    """The block moved under callbacks; a bare top-level `ema` is an unknown key."""
    with pytest.raises(ValidationError):
        TrainingConfig.from_dict({"ema": {"decay": 0.99}})


def test_an_empty_callbacks_config_serializes_as_before(tmp_path):
    """No `ema_weight_averaging` key anywhere, so an existing CallbacksConfig dump is unchanged."""
    config = CallbacksConfig()
    assert config.ema_weight_averaging is None
    assert "ema_weight_averaging" not in config.to_dict()
    assert "ema_weight_averaging" not in json.loads(config.to_json())


def test_a_populated_callbacks_config_without_the_block_serializes_as_before():
    """Setting an unrelated callback key does not pull in ema_weight_averaging."""
    from cuvis_ai_schemas.training.callbacks import LearningRateMonitorConfig

    before = CallbacksConfig(learning_rate_monitor=LearningRateMonitorConfig())
    after = CallbacksConfig(
        learning_rate_monitor=LearningRateMonitorConfig(), ema_weight_averaging=None
    )
    assert before.to_dict() == after.to_dict()
    assert "ema_weight_averaging" not in before.to_dict()


def test_a_trainrun_without_the_block_writes_no_ema_weight_averaging_key(tmp_path):
    run = TrainRunConfig(
        name="run",
        data=DataConfig(data_module="cu3s"),
        training=TrainingConfig(),
    )
    path = tmp_path / "trainrun.yaml"
    run.save_to_file(path)
    assert "ema_weight_averaging" not in path.read_text(encoding="utf-8")


def test_the_block_round_trips_through_dict_json_and_yaml(tmp_path):
    block = EMAWeightAveragingConfig(
        decay=0.993,
        decay_warmup_tau=100,
        update_every_n_steps=2,
        update_starting_at_step=10,
        update_starting_at_epoch=1,
        evaluate_with="live",
    )
    config = TrainingConfig(callbacks=CallbacksConfig(ema_weight_averaging=block))
    dumped = config.to_dict()["callbacks"]["ema_weight_averaging"]
    assert dumped == {
        "decay": 0.993,
        "update_every_n_steps": 2,
        "update_starting_at_step": 10,
        "update_starting_at_epoch": 1,
        "decay_warmup_tau": 100.0,
        "evaluate_with": "live",
    }
    assert TrainingConfig.from_dict(config.to_dict()) == config
    assert TrainingConfig.from_json(config.to_json()) == config
    run = TrainRunConfig(name="run", data=DataConfig(data_module="cu3s"), training=config)
    path = tmp_path / "trainrun.yaml"
    run.save_to_file(path)
    assert "ema_weight_averaging:" in path.read_text(encoding="utf-8")
    assert TrainRunConfig.load_from_file(path) == run


def test_explicit_null_is_left_out_of_every_dump(tmp_path):
    """An explicit null and an omitted key dump identically (exclusion on this field alone)."""
    omitted = CallbacksConfig()
    explicit_null = CallbacksConfig(ema_weight_averaging=None)
    assert omitted.to_dict() == explicit_null.to_dict()
    assert omitted.to_json() == explicit_null.to_json()


def test_the_block_round_trips_through_the_proto_bytes():
    pytest.importorskip("cuvis_ai_schemas.grpc.v1.cuvis_ai_pb2")
    with_block = TrainingConfig(
        callbacks=CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig(decay=0.99))
    )
    assert TrainingConfig.from_proto(with_block.to_proto()) == with_block
    without = TrainingConfig()
    assert b'"ema_weight_averaging"' not in without.to_proto().config_bytes
    assert TrainingConfig.from_proto(without.to_proto()) == without
