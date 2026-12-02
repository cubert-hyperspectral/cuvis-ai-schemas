"""Round trip of a capability's hparam spec through the NodeInfo proto message."""

from __future__ import annotations

import pytest
from hypothesis import given, settings

from cuvis_ai_schemas.grpc.conversions import hparam_spec_to_proto, proto_to_hparam_spec
from cuvis_ai_schemas.plugin import HparamSpec
from cuvis_ai_schemas.testing.strategies import hparam_spec_strategy


@pytest.mark.parametrize(
    "spec",
    [
        HparamSpec(type="int", default=5, min=1, max=31, description="Pooling window"),
        HparamSpec(type="int", required=True, min=1),
        HparamSpec(type="float", default=0.5),
        HparamSpec(type="bool", default=False),
        HparamSpec(type="str", nullable=True),
        HparamSpec(type="enum", choices=["abs", "sq"], default="sq"),
        HparamSpec(type="int", list=True, default=[1, 2]),
        HparamSpec(type="json", default={"points": [[1, 2.5]], "label": None, "on": True}),
        HparamSpec(type="json", required=True, description="Points as [x, y] pairs"),
        HparamSpec(type="json", default=[]),
        HparamSpec(type="json", default=False),
        HparamSpec(type="json", default=0),
        HparamSpec(type="json", default=""),
    ],
)
def test_round_trip(spec: HparamSpec) -> None:
    message = hparam_spec_to_proto("p", spec)
    assert message.name == "p"
    assert proto_to_hparam_spec(message) == spec


def test_unset_bounds_have_no_presence() -> None:
    message = hparam_spec_to_proto("p", HparamSpec(type="int", default=1, min=0))
    assert message.HasField("min")
    assert not message.HasField("max")


def test_default_keeps_its_json_type() -> None:
    message = hparam_spec_to_proto("p", HparamSpec(type="float", default=1))
    assert message.default_json == "1"
    assert hparam_spec_to_proto("p", HparamSpec(type="str", nullable=True)).default_json == ""


@given(spec=hparam_spec_strategy())
@settings(max_examples=100)
def test_every_valid_spec_survives_the_wire(spec: HparamSpec) -> None:
    assert proto_to_hparam_spec(hparam_spec_to_proto("p", spec)) == spec


def test_converter_writes_standard_json_only() -> None:
    """A spec built past validation with a NaN default is refused, not written as ``NaN``."""
    broken = HparamSpec.model_construct(type="float", default=float("nan"))
    with pytest.raises(ValueError, match="JSON"):
        hparam_spec_to_proto("p", broken)
