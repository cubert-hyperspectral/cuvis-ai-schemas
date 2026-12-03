"""A manifest without hparams is written as the previous release wrote it.

The yaml files under ``data/`` were written by ``write_plugin_manifest`` of
cuvis-ai-schemas 0.14.4, the json files by its ``to_json``. Parsing a manifest
and writing it again has to give the same bytes (only the platform's line
ending is normalised, since the writer opens its file in text mode), and its
dict and JSON forms have to carry the same keys and values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cuvis_ai_schemas.plugin import parse_plugin_manifest, write_plugin_manifest

_DATA = Path(__file__).parent / "data"
_GOLDEN = ["git_source_written_by_0_14_4.yaml", "local_source_written_by_0_14_4.yaml"]


def _lf(raw: bytes) -> bytes:
    return raw.replace(b"\r\n", b"\n")


@pytest.mark.parametrize("name", _GOLDEN)
def test_manifest_without_hparams_is_written_as_0_14_4_wrote_it(name: str, tmp_path: Path) -> None:
    golden = _DATA / name
    manifest = parse_plugin_manifest(yaml.safe_load(golden.read_text(encoding="utf-8")))

    written = tmp_path / name
    write_plugin_manifest(manifest, written)

    assert _lf(written.read_bytes()) == _lf(golden.read_bytes())


@pytest.mark.parametrize("name", ["git_source", "local_source"])
def test_manifest_without_hparams_dumps_as_0_14_4_dumped_it(name: str) -> None:
    """The dict and JSON forms travel to servers on older schemas, which refuse a new key."""
    golden = _DATA / f"{name}_written_by_0_14_4.yaml"
    json_by_0_14_4 = (_DATA / f"{name}_to_json_by_0_14_4.json").read_text(encoding="utf-8")
    manifest = parse_plugin_manifest(yaml.safe_load(golden.read_text(encoding="utf-8")))

    assert manifest.to_json() == json_by_0_14_4.rstrip("\r\n")
    assert manifest.to_dict() == json.loads(json_by_0_14_4)
    assert manifest.model_dump() == json.loads(json_by_0_14_4)


def test_golden_manifests_cover_the_optional_blocks() -> None:
    """The git golden carries ports, a data module, weights and extras; neither has hparams."""
    git_golden = (_DATA / _GOLDEN[0]).read_text(encoding="utf-8")

    for key in ("input_specs:", "kind: data_module", "weights:", "aux_files:", "extras:"):
        assert key in git_golden
    for name in _GOLDEN:
        data = yaml.safe_load((_DATA / name).read_text(encoding="utf-8"))
        assert all("hparams" not in entry for entry in data["capabilities"])
