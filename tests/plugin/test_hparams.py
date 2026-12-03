"""Tests for the hyper-parameter specs a capability entry declares."""

from __future__ import annotations

import json
import tracemalloc
from decimal import Decimal

import pytest
import yaml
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


def test_bounds_refuse_booleans_and_integers_a_double_cannot_hold():
    """The wire carries a bound as a double, so a bound has to survive that unchanged."""
    with pytest.raises(ValidationError, match="boolean"):
        HparamSpec(type="int", default=5, min=True, max=10)
    with pytest.raises(ValidationError, match="exactly"):
        HparamSpec(type="int", default=5, max=2**63 - 1)
    with pytest.raises(ValidationError, match="exactly"):
        HparamSpec(type="int", default=2**53 + 1, max=2**53 + 1)
    with pytest.raises(ValidationError, match="exactly"):
        HparamSpec(type="int", default=2**53, min=2**53 + 1)
    assert HparamSpec(type="int", default=2**62, max=2**63).max == 2**63
    # 2**62 + 1 becomes 2**62 as a double: a range check on rounded values would let it pass.
    with pytest.raises(ValidationError, match="range"):
        HparamSpec(type="int", default=2**62 + 1, max=2**62)


def test_bound_is_a_number_not_text():
    """A quoted number would be converted without the exactness check, so it is refused."""
    with pytest.raises(ValidationError, match="number"):
        HparamSpec(type="int", default=5, max="9223372036854775807")
    with pytest.raises(ValidationError, match="number"):
        HparamSpec(type="float", default=0.5, max=Decimal("1"))
    assert HparamSpec(type="float", default=0.5, min=0, max=1.5).max == 1.5


def test_list_of_enum_checks_each_item_against_the_choices():
    spec = HparamSpec(type="enum", list=True, choices=["abs", "sq"], default=["abs", "sq"])
    assert spec.default == ["abs", "sq"]
    with pytest.raises(ValidationError, match="choices"):
        HparamSpec(type="enum", list=True, choices=["abs", "sq"], default=["abs", "cube"])


def test_json_default_from_yaml_anchors_is_refused_not_expanded():
    """A cycle never ends and an alias graph of a few hundred bytes holds millions of values."""
    cycle = yaml.safe_load("d: &d [*d]")["d"]
    with pytest.raises(ValidationError, match="JSON"):
        HparamSpec(type="json", default=cycle)

    levels = 22
    document = "a0: &a0 [1, 2]\n" + "".join(
        f"a{level}: &a{level} [*a{level - 1}, *a{level - 1}]\n" for level in range(1, levels + 1)
    )
    graph = yaml.safe_load(document)[f"a{levels}"]
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="json", default=graph)
    assert "JSON" in refused.value.errors()[0]["msg"]


def test_json_default_size_is_bounded():
    """10,000 values at most, the value itself counted: 9,999 items is the largest flat list."""
    assert HparamSpec(type="json", default=list(range(9_999))).default[-1] == 9_998
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="json", default=list(range(10_000)))
    assert "10,000" in refused.value.errors()[0]["msg"]


def test_self_containing_list_is_refused_without_queueing_its_items():
    """The budget counts values as they are queued, so a cycle cannot pile them up first."""
    items: list[object] = [None] * 2_000
    items.append(items)

    tracemalloc.start()
    try:
        with pytest.raises(ValidationError):
            HparamSpec(type="json", default=items)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024


def test_json_default_nesting_is_bounded():
    """A value nested deeper than the serializers go would validate and then fail to dump."""

    def nested(levels: int) -> object:
        value: object = 0
        for _ in range(levels):
            value = [value]
        return value

    entry = PluginCapabilityEntry(
        class_name="pkg.mod.Node", hparams={"deep": {"type": "json", "default": nested(32)}}
    )
    assert json.loads(entry.to_json())["hparams"]["deep"]["default"] == nested(32)
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="json", default=nested(33))
    assert "32 levels" in refused.value.errors()[0]["msg"]


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "str", "default": "\ud800"},
        {"type": "str", "list": True, "default": ["fine", "\ud800"]},
        {"type": "enum", "choices": ["\ud800"], "required": True},
        {"type": "json", "default": {"key": ["\ud800"]}},
        {"type": "json", "default": {"\ud800": 1}},
    ],
    ids=["str-default", "list-item", "choice", "json-value", "json-key"],
)
def test_text_in_a_spec_is_text_the_wire_can_carry(spec):
    """A lone surrogate validates as str and then fails in to_json and in the proto string."""
    with pytest.raises(ValidationError, match="surrogate"):
        HparamSpec(**spec)


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "int", "default": 2**63},
        {"type": "int", "default": 2**64 - 1},
        {"type": "int", "default": -(2**63) - 1},
        {"type": "float", "default": 10**5000},
        {"type": "int", "list": True, "default": [1, 10**5000]},
        {"type": "enum", "choices": [10**5000], "required": True},
        {"type": "json", "default": {"k": [10**5000]}},
    ],
    ids=["above", "unsigned-edge", "below", "float-default", "list-item", "choice", "json-value"],
)
def test_integer_in_a_spec_fits_in_signed_64_bits(spec):
    """Not every reader holds more exactly, and a much larger one cannot even be written."""
    with pytest.raises(ValidationError) as refused:
        HparamSpec(**spec)
    assert "signed 64 bit" in refused.value.errors()[0]["msg"]


def test_integers_at_the_signed_64_bit_edges_are_carried():
    for edge in (-(2**63), 2**63 - 1):
        spec = HparamSpec(type="int", default=edge)
        assert HparamSpec.from_json(spec.to_json()) == spec
        assert HparamSpec(type="json", default=[edge]).default == [edge]


def test_message_for_a_huge_integer_of_the_wrong_type_is_still_a_refusal():
    """Python 3.11 and 3.12 cannot print such an integer; the refusal has to name the rule."""
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="int", list=True, default=10**5000)
    assert "list" in refused.value.errors()[0]["msg"]


def test_error_for_a_wrong_default_stays_short():
    """The message names the value without writing all of it out."""
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="int", default=list(range(100_000)))
    assert len(refused.value.errors()[0]["msg"]) < 300


def test_error_for_a_nested_default_stays_short():
    """A repr bounded per level still multiplies: six items on each of six levels."""
    value: object = [1, 2]
    for _ in range(8):
        value = [value] * 10
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="json", default=value)
    message = refused.value.errors()[0]["msg"]
    assert "10,000 values" in message
    assert len(message) < 300


@pytest.mark.parametrize("bound", [10**4000, 10**5000], ids=["4000 digits", "5000 digits"])
def test_error_for_an_oversized_bound_names_the_rule_and_stays_short(bound):
    """An integer no double holds is refused in one line, also one Python cannot print."""
    with pytest.raises(ValidationError) as refused:
        HparamSpec(type="int", required=True, max=bound)
    message = refused.value.errors()[0]["msg"]
    assert "double" in message
    assert len(message) < 300


def test_bound_is_a_double_so_an_exact_integer_past_64_bits_is_a_bound():
    """The 64 bit rule is for integers a spec carries; a bound is kept and sent as a double."""
    spec = HparamSpec(type="float", required=True, max=2**64)
    assert isinstance(spec.max, float)
    assert spec.max == 2.0**64


def test_description_is_text_the_wire_can_carry():
    with pytest.raises(ValidationError, match="description"):
        HparamSpec(type="int", default=1, description="lone surrogate \ud800 here")
    assert HparamSpec(type="int", default=1, description="Fenster in µm").description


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
