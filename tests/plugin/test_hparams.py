"""Tests for the hyper-parameter specs a capability entry declares."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from cuvis_ai_schemas.plugin import HparamSpec, PluginCapabilityEntry


def test_int_spec_with_range_and_default():
    spec = HparamSpec(type="int", default=5, min=1, max=31, description="Pooling window")
    assert spec.default == 5
    assert spec.required is False
    assert spec.nullable is False


def test_required_spec_has_no_default():
    assert HparamSpec(type="int", required=True).default is None
    with pytest.raises(ValidationError, match="required"):
        HparamSpec(type="int", required=True, default=3)


def test_optional_spec_without_default_must_be_nullable():
    assert HparamSpec(type="str", nullable=True).default is None
    with pytest.raises(ValidationError, match="nullable"):
        HparamSpec(type="str")


@pytest.mark.parametrize(
    ("kind", "value"),
    [("int", 1.5), ("int", True), ("float", "x"), ("bool", 1), ("str", 3)],
)
def test_default_must_match_type(kind, value):
    with pytest.raises(ValidationError, match="default"):
        HparamSpec(type=kind, default=value)


def test_float_accepts_int_default():
    assert HparamSpec(type="float", default=1).default == 1


def test_default_outside_range_rejected():
    with pytest.raises(ValidationError, match="range"):
        HparamSpec(type="int", default=40, min=1, max=31)


def test_min_above_max_rejected():
    with pytest.raises(ValidationError, match="min"):
        HparamSpec(type="float", default=0.5, min=1.0, max=0.0)


def test_range_only_for_numbers():
    with pytest.raises(ValidationError, match="min"):
        HparamSpec(type="str", default="a", min=1)


def test_enum_needs_choices_and_default_among_them():
    spec = HparamSpec(type="enum", choices=["abs", "sq"], default="abs")
    assert spec.choices == ["abs", "sq"]
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", default="abs")
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", choices=["abs", "abs"], default="abs")
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", choices=["abs", "sq"], default="cube")


def test_choices_only_for_enum():
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="int", default=1, choices=[1, 2])


def test_list_spec_checks_each_item():
    spec = HparamSpec(type="int", list=True, default=[1, 2], min=0)
    assert spec.default == [1, 2]
    with pytest.raises(ValidationError, match="list"):
        HparamSpec(type="int", list=True, default=3)
    with pytest.raises(ValidationError, match="range"):
        HparamSpec(type="int", list=True, default=[1, -1], min=0)


@pytest.mark.parametrize(
    "default",
    [{"a": [1, 2.5, None, True]}, [[1, 2], [3, 4]], "text", "", 0, False, 1.5, {}, []],
)
def test_json_spec_takes_any_json_default(default):
    assert HparamSpec(type="json", default=default).default == default


def test_json_spec_without_default_is_required_or_nullable():
    assert HparamSpec(type="json", required=True).default is None
    assert HparamSpec(type="json", nullable=True).default is None
    with pytest.raises(ValidationError, match="nullable"):
        HparamSpec(type="json")


@pytest.mark.parametrize(
    "default",
    [
        object(),
        {1: "a"},
        (1, 2),
        {"a": {1, 2}},
        {"a": float("nan")},
        [float("inf")],
        [[float("-inf")]],
    ],
)
def test_json_spec_refuses_what_json_cannot_carry(default):
    with pytest.raises(ValidationError, match="JSON"):
        HparamSpec(type="json", default=default)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"min": 0}, "min"),
        ({"max": 1}, "max"),
        ({"choices": [1]}, "choices"),
        ({"list": True}, "list"),
    ],
)
def test_json_spec_refuses_bounds_choices_and_list(extra, message):
    with pytest.raises(ValidationError, match=message):
        HparamSpec(type="json", default=[], **extra)


@pytest.mark.parametrize(
    "choices",
    [
        [object()],
        [["a"]],
        [{"a": 1}],
        [True, False],
        [None, "a"],
        [float("nan")],
        [1.0, float("inf")],
    ],
)
def test_enum_choices_are_json_scalars(choices):
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", required=True, choices=choices)


def test_enum_choices_are_unique_as_values():
    with pytest.raises(ValidationError, match="unique"):
        HparamSpec(type="enum", required=True, choices=[1, 1.0])
    assert HparamSpec(type="enum", required=True, choices=[1, "1"]).choices == [1, "1"]


def test_enum_default_matches_a_choice_in_type_too():
    assert HparamSpec(type="enum", choices=[1, 2], default=2).default == 2
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", choices=[1, 2], default=2.0)
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", choices=["1", "2"], default=1)
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", choices=[True], default=1)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_default_and_bounds_refused(value):
    with pytest.raises(ValidationError, match="finite"):
        HparamSpec(type="float", default=value)
    with pytest.raises(ValidationError, match="finite"):
        HparamSpec(type="float", list=True, default=[0.5, value])
    with pytest.raises(ValidationError, match="finite"):
        HparamSpec(type="float", default=0.5, min=value)
    with pytest.raises(ValidationError, match="finite"):
        HparamSpec(type="float", default=0.5, max=value)


def test_capability_hparams_keys_are_identifiers():
    entry = PluginCapabilityEntry(
        class_name="pkg.mod.Node",
        hparams={"window": {"type": "int", "default": 5}},
    )
    assert entry.hparams["window"].default == 5
    with pytest.raises(ValidationError, match="identifier"):
        PluginCapabilityEntry(
            class_name="pkg.mod.Node", hparams={"not-valid": {"type": "int", "default": 5}}
        )


def test_int_bounds_are_whole_numbers():
    assert HparamSpec(type="int", default=2, min=1, max=3.0).max == 3
    assert HparamSpec(type="float", default=2, min=1.5).min == 1.5
    with pytest.raises(ValidationError, match="whole"):
        HparamSpec(type="int", default=2, min=1.5)
    with pytest.raises(ValidationError, match="whole"):
        HparamSpec(type="int", list=True, default=[2], max=3.5)


def test_capability_hparams_absent_by_default():
    entry = PluginCapabilityEntry(class_name="pkg.mod.Node")
    assert entry.hparams is None
    assert "hparams" not in entry.model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "dump",
    [
        lambda model: model.model_dump(),
        lambda model: model.model_dump(mode="json"),
        lambda model: model.to_dict(),
        lambda model: json.loads(model.to_json()),
    ],
    ids=["model_dump", "model_dump_json_mode", "to_dict", "to_json"],
)
def test_undeclared_hparams_are_left_out_of_every_dump(dump):
    """A reader on an older release refuses the key, so it only appears when declared."""
    assert "hparams" not in dump(PluginCapabilityEntry(class_name="pkg.mod.Node"))
    explicit_null = PluginCapabilityEntry.model_validate(
        {"class_name": "pkg.mod.Node", "hparams": None}
    )
    assert "hparams" not in dump(explicit_null)

    no_parameters = PluginCapabilityEntry(class_name="pkg.mod.Node", hparams={})
    assert dump(no_parameters)["hparams"] == {}
    declared = PluginCapabilityEntry(
        class_name="pkg.mod.Node", hparams={"window": {"type": "int", "default": 5}}
    )
    assert dump(declared)["hparams"]["window"]["default"] == 5


def test_data_module_entry_has_no_hparams():
    with pytest.raises(ValidationError, match="hparams"):
        PluginCapabilityEntry(
            class_name="pkg.mod.Data",
            kind="data_module",
            data_module_name="data",
            hparams={},
        )
