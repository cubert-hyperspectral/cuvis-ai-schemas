# cuvis-ai-schemas

The dependency-light **schema/contract layer** of the Cuvis.AI ecosystem. Pure Pydantic v2
models that define the wire and disk formats every other repo speaks: `PipelineConfig`,
`NodeConfig`, `PortSpec`, `PluginManifest`, `TrainerConfig`, and the execution types
(`Context`, `Artifact`, `Metric`), plus enums and the generated gRPC v1 stubs. Because
`cuvis-ai-core` and `cuvis-ai` both depend on this package, **changes here ripple the
widest** — treat schema edits as breaking-by-default and check downstream consumers.

## Part of the Cuvis.AI ecosystem

`cuvis-ai-schemas` (contracts, this repo) → `cuvis-ai-core` (framework: Node base class,
pipeline engine, gRPC, training) → `cuvis-ai` (node/operator library + CLIs) → plugins.
`cuvis-ai-agentic-skills` is a Claude Code plugin; `dev-docs` holds internal ticket docs.

Terms: the framework's words are defined once in cuvis-ai's
[GLOSSARY.md](https://github.com/cubert-hyperspectral/cuvis-ai/blob/main/GLOSSARY.md); prose, docs and new
names use them.

## Layout

- `cuvis_ai_schemas/base.py` — `BaseSchemaModel`, the root of every schema.
- `cuvis_ai_schemas/pipeline/` — `PipelineConfig`, `NodeConfig`, `PortSpec`, ports, connections.
- `cuvis_ai_schemas/plugin/` — `GitPluginConfig`, `LocalPluginConfig`, `PluginManifest` (the
  plugin-manifest format). Pipelines reference plugins by bare name string (`plugins: [name, ...]`).
- `cuvis_ai_schemas/training/` — `TrainerConfig`, optimizer/scheduler/data/callbacks configs.
- `cuvis_ai_schemas/execution/` — `Context`, `Artifact`, `Metric`, `InputStream`.
- `cuvis_ai_schemas/enums/` — `NodeCategory`, `NodeTag`, `ExecutionStage`.
- `cuvis_ai_schemas/extensions/` — UI icons (SVG) + extension config.
- `cuvis_ai_schemas/grpc/v1/` — **generated** protobuf stubs (`*_pb2`, `*_pb2_grpc`).

## Build & test

- Install (dev): `uv sync --all-extras --dev`. Extras: `[proto]`, `[torch]`, `[numpy]`,
  `[lightning]`, `[testing]` (hypothesis), `[full]`. Use `uv`, never bare `pip`.
  **Gotcha:** `uv sync --extra dev` alone *uninstalls* the other extras (torch/proto/…) and
  breaks test collection — always sync with `--all-extras`.
- Tests: `uv run pytest tests/ -v` (`xfail_strict=true` — an unexpected pass is a failure).
  `tests/` mirrors the package layout (`pipeline/`, `training/`, …) and runs with
  `--import-mode=importlib` (duplicate basenames like two `test_config.py`); no
  `__init__.py`/conftest needed.
- Property-based tests use the shipped `cuvis_ai_schemas.testing` module (importable
  Hypothesis strategies + round-trip assertions), behind `[testing]`, reusable downstream.
- Cross-repo check: `cuvis-ai-core` resolves schemas as a local editable in dev, so
  `cd ../../cuvis-ai-core && uv run pytest` exercises local schema edits before landing.

## Key abstraction

`BaseSchemaModel` (`base.py`) extends `pydantic.BaseModel` with `to_dict`/`from_dict`,
`to_json`/`from_json`, `to_proto`/`from_proto`. Config is strict: `extra="forbid"`,
`validate_assignment=True` — unknown fields raise, so keep configs exact.

## Conventions

- ruff line length **100**, double quotes; interrogate docstring coverage **95%** (strict,
  `ignore-nested-functions=false` — nested helper functions need docstrings too).
- `torch` is lazy-imported inside `PortSpec.is_compatible_with` only; importing pipeline
  configs needs no torch (the `[torch]` extra stays optional).
- `TrainingConfig.to_dict_config()` returns an OmegaConf `DictConfig` when omegaconf is
  installed, else a plain dict — patch `sys.modules` to test either branch deterministically.
- `grpc/v1/*_pb2*` are **generated — never hand-edit**; regenerate from the proto source.
- A `.githooks` pre-commit runs `ruff format` + `ruff check --fix`.
- No Jira IDs / "Phase N" / migration tags in shipped code, comments, or docstrings.
- No Claude/AI mentions or `Co-Authored-By` trailers in commit messages.

<!-- codegraph:start -->
## Code graph (codegraph)

This repo is indexed locally with [codegraph](https://github.com/colbymchenry/codegraph) (MIT). The
index lives in `.codegraph/` inside each checkout, and git ignores it.

Setup, once per machine:

- `npm i -g @colbymchenry/codegraph@1.6.7`
- set `DO_NOT_TRACK=1` as a user environment variable, so codegraph sends no telemetry
- register `codegraph serve --mcp --no-telemetry` as an MCP server named `codegraph` in your MCP
  client, with `DO_NOT_TRACK=1` and `CODEGRAPH_MCP_TOOLS=explore,node,search,callers,impact` in its
  environment (without that list the server offers only `codegraph_explore`)
- in each checkout or worktree: `codegraph init --local-only`

Use it like this:

- Before editing a function, class or method, run `codegraph impact <symbol>` (MCP tool
  `codegraph_impact`) and look at its dependents. Before a commit, do the same for the symbols your
  diff touches.
- The MCP server keeps the index of its own checkout fresh. Before a CLI query, or an MCP query on
  another checkout, run `codegraph sync` in that checkout.
- `codegraph callers <symbol>` lists the call sites. Renames go through it plus a text search;
  codegraph has no rename tool.
- `codegraph explore "<question>"` answers questions about how a part of the code works.
- codegraph does not see QML usage, gRPC calls between repos, or class names written as strings in
  YAML pipelines and manifests. Use grep for those.
- Zero callers does not prove a symbol is unused. Confirm with grep before deleting anything.
- Without codegraph installed, do the same checks with grep.
<!-- codegraph:end -->
