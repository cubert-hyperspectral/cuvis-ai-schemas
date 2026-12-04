# Changelog

## 0.15.1 - 2026-12-04

- `README.md` and `CLAUDE.md` point to the Cuvis.AI glossary in cuvis-ai (`GLOSSARY.md`), which defines the framework's terms once. No code change.

## 0.15.0 - 2026-12-03

- Added `PackagePluginSource`, a third plugin manifest source: a prebuilt package from a named package index (`package_name`, an exact `version` pin such as `==0.1.0`, and `index`, a lower-case name such as `cubert-closed`). The manifest names the index only; each host maps the name to a registry URL or a wheel folder in its own configuration, so URLs, paths and credentials never appear in a manifest. The pin names one release without a local label; since a resolver reads `==0.1.0` as also matching `0.1.0+cpu`, an installer checks the installed version against `pinned_version` itself, both parsed as versions and with the local label counted (`1.0` and `1.0.0` are one release, `1.0.0+cpu` is another). Every node of a package source declares `hparams`. `parse_plugin_manifest` and `load_plugin_manifest` pick the source from the keys (`repo`/`tag`, `index`/`version`, `path`); keys of another source are rejected.
- Added `HparamSpec` and an optional `hparams` mapping on `PluginCapabilityEntry`: each constructor parameter's type (`int`, `float`, `bool`, `str`, `enum`, a `list` of one of them, or `json`), default, `required`, `nullable`, inclusive `min` and `max`, enum `choices` and a description, checked against each other at load. `json` is the type of a parameter the others do not describe (a mapping, a nested list, a mixed union): its default is any JSON value of at most 10,000 values (the value itself and every item in it counted), nested at most 32 levels deep, and it takes no `list` flag, bounds or choices. The size check counts before it follows, so YAML anchors that make a value contain itself, or expand to millions of values, are refused without being walked (printing the pydantic error still renders the whole input, as it does for any field). Every value in a spec is one the wire carries: `NaN` and infinity are refused as default and as bound, an integer (a default, a list item, a choice, a number inside a `json` default) fits in signed 64 bits, `-2**63` to `2**63 - 1` (not every reader holds a larger one exactly, and a much larger one cannot be written once its text passes Python's digit limit; a `float` parameter takes such a number as a float, `1e30`), a bound is an `int` or a `float` (not a boolean, not text) that a double holds exactly (`2**63 - 1` is refused, `2**63` is not), the bounds of an `int` are whole numbers, choices are strings or finite numbers that differ as values (`1` and `1.0` are one choice), an enum default matches a choice in type too, and no string in a spec (the description, a default, a choice, a string or a key inside a `json` default) holds a lone surrogate. Data module entries carry none. A manifest without `hparams` is written and dumped exactly as before: the key is left out of the YAML writer, `to_dict`, `to_json` and `model_dump` while unset, so a reader on an earlier release still takes such a manifest. Two manifests written by 0.14.4 are kept as test data, as YAML and as `to_json` text, and both forms are compared character for character. `write_plugin_manifest` now turns a manifest into YAML text before it opens the file, so a manifest that cannot be dumped leaves an existing file as it was (a failure while the text goes to disk can still cut the file short).
- `NodeInfo` gains `doc_summary` (field 10), `repeated HparamSpec hparams` (field 11), `NodeAvailability availability` (field 12: `UNSPECIFIED` = not checked, `AVAILABLE`, `NEEDS_ACCESS` when the host has no location for the plugin's index) and `bool hparams_declared` (field 13). The flag is true when the node's parameters were published, also for a node without parameters, so a client tells "no parameters" from "no specs known"; an older server leaves it false. `hparam_spec_to_proto` and `proto_to_hparam_spec` in `cuvis_ai_schemas.grpc.conversions` carry a spec over the wire, with the default and each choice as standard JSON so their types survive. `HparamSpec.type` is text on the wire: a client shows a type it does not know as raw JSON, the way it shows `json`, and `proto_to_hparam_spec` reads such a type as `json` (the default kept, list flag, bounds and choices dropped). A message that is not a valid spec (JSON that does not parse or is nested deeper than the parser goes, a default the spec rules refuse, fields that contradict each other) raises `ValueError`, so a reader can skip one entry.
- Additive on the wire (`buf breaking` against 0.14.4 passes). A manifest that uses a package source or `hparams` needs this release to parse: older schemas reject the unknown keys, so consumers raise their floor before such a manifest ships.
- Added `EMAWeightAveragingConfig` (exported from `cuvis_ai_schemas.training`) under `TrainingConfig.callbacks.ema_weight_averaging`: the weight-averaging block of a training run. Fields mirror `pytorch_lightning.callbacks.EMAWeightAveraging` where their meaning matches, plus `decay_warmup_tau` and `evaluate_with`: `decay` in (0, 1] (default 0.999); `update_every_n_steps` optimizer steps between updates, 0 meaning epoch-only averaging (default 1); `update_starting_at_step` the first step index that may update (default unset); `update_starting_at_epoch` adds one update at every epoch end from that epoch on, unset meaning no epoch-end updates (default unset); `decay_warmup_tau` the warm-up time constant in updates (the decay ramps up as `decay * (1 - exp(-updates / tau))`; 0, the default, keeps it constant); `evaluate_with`: the weights validation, test and the final model use, `averaged` (the default) or `live`. A config with `update_every_n_steps: 0` and no `update_starting_at_epoch` is refused: no update would ever run. Unknown keys are refused, as everywhere else in the schemas. Built by cuvis-ai-core, not by `create_callbacks_from_config`.
- `ema_weight_averaging` is excluded from every dump while unset (the other callback keys keep their dump behaviour): `to_dict`, `to_json`, `save_to_file` and the proto bytes leave it out, so readers that predate it still read such configs, and an explicit `null` dumps the same as an omitted key. A config that sets it needs a cuvis-ai-core that knows the field; older cores refuse the unknown key.
- The weight-averaging block needs no proto change: `TrainingConfig` travels as JSON bytes. The Hypothesis strategies cover `EMAWeightAveragingConfig`.

## 0.14.4 - 2026-10-29

- Added `CalibrationConfig` (exported from `cuvis_ai_schemas.training`) and `TrainRunConfig.calibration`: what the decider thresholds are calibrated to on the validation split. `objective` is `f1` (the default), `precision` or `recall`; `target` is a number in [0, 1], required for precision and recall and refused with f1; `level` is `pixels` (the default) or `frames`, and f1 keeps the default because it calibrates by each decider's own rule. Unknown keys are refused, as everywhere else in the schemas.
- A trainrun without the block serializes as in 0.14.3: the field is left out of `to_dict`, `to_json`, `save_to_file` and the proto bytes while it is unset, so readers on 0.14.3 or earlier still read runs written with 0.14.4. A trainrun that carries the block needs cuvis-ai-core 0.19.1 or later to be restored; earlier cores refuse the unknown key.
- No proto change: `TrainRunConfig` travels as JSON bytes. The Hypothesis strategies cover `CalibrationConfig`.

## 0.14.3 - 2026-10-27

- Added `NodeProfilingStats.flops_per_call` (`optional int64`, field 11): the floating-point operations of one forward of the node (matrix multiplication, convolution, attention), counted on its first forward after a profiling reset. Unset for the data-loading rows, a server that does not count, or a count that failed; a set 0 means the node ran none of the counted operations, so clients test presence (`HasField`), not the value.
- The `NodeProfilingStats` dataclass gains `flops_per_call: int | None = None` as its last field (positional construction of the ten timing fields is unchanged) and a `gflop_per_s` property: the count over the mean time, `None` without a count or a positive mean. For GPU nodes the rate needs CUDA-synchronized timing.
- Additive and wire-compatible (`buf breaking` against 0.14.2 passes): an older parent that does not know field 11 passes it through to the client. cuvis-ai-core 0.18.7 fills it.

## 0.14.2 - 2026-10-20

- Added `TrainResponse.event`, a `TrainEvent` on every RUNNING response that reports progress (`TrainHook`: fit start, statistical node start, progress and end, epoch start, train progress, validation start, progress and end, epoch end, fit end, checkpoint restored, calibration start, progress and end, evaluation start, progress and end, post-fit end) with the split, a `FrameProgress` in frames of the pass (total 0 when the loader has no length or the trainer limits the pass), an `EpochProgress` (one-based `current`, `total` 0 when unlimited; on fit end the completed-epoch count), the fitted `node` on the statistical hooks, a `CheckpointRestored`, a `CalibrationOutcome` and an `EvaluationOutcome`. The opening status sentence of a phase and the terminal COMPLETE, ERROR and CANCELLED responses carry no event; the results of a run travel in the events and the COMPLETE response keeps an empty `metrics` map. `Context.epoch` stays zero-based.
- `CalibrationOutcome` is data, not a sentence: a `CalibrationPhaseSkip` with detail, the frame counts, and one `DeciderCalibration` per decider with `DeciderCalibrationStatus`, `DeciderSkip`, a `ThresholdChange` per threshold, the metrics at the chosen thresholds and `thresholds_present`.
- Added `TRAINER_TYPE_CALIBRATION`: the post-fit steps (threshold calibration on the validation split, then the validation and test evaluation) on a session that already holds trained weights, without a fit; cuvis-ai-core 0.18.6 serves it.
- No Pydantic change: `TrainingConfig` and `TrainRunConfig` are unchanged.

## 0.14.1 - 2026-10-02

- Restored the `ClearPluginCacheRequest` and `ClearPluginCacheResponse` messages, without their RPC: cuvis-ai-core 0.17.x names both when it imports its service, and a 0.17.x server composes its child environments with the newest schemas, so since 0.14.0 none of them started. The `ClearPluginCache` RPC stays removed.

## 0.14.0 - 2026-10-01

- Removed, breaking: the `ClearPluginCache` RPC of `CuvisAIService` and its `ClearPluginCacheRequest` / `ClearPluginCacheResponse` messages. They served the clone-era plugin cache that cuvis-ai-core retired in favour of the orchestrator's composed environments; the server has answered `UNIMPLEMENTED` since cuvis-ai-core 0.18.0. This release requires cuvis-ai-core 0.18.0 or later: earlier cores dereference the two messages when they build their service stub and fail at import against a schemas without them (cuvis-ai-core 0.17.5 pins `cuvis-ai-schemas<0.13`; older 0.17 releases have no upper bound and must be pinned to a schemas release before this one). CuvisNEXT's proto copy drops the RPC at its next sync.

## 0.13.0 - 2026-10-01

- Added `extras: list[str] = []` to the plugin manifest base (after `package_name`): the pip extras of the plugin's own package that the env composer installs whenever the manifest is in a pipeline's plugin set, united with the selected data module's extras. Names are PEP 508 extra names normalised per PEP 685 (lower-case, separator runs collapsed to `-`); a duplicate after normalisation is rejected. `write_plugin_manifest` omits an empty `extras`, so manifests without extras are written byte-identically to 0.12.
- `parse_plugin_manifest` and `load_plugin_manifest` pick the source model from the keys present (`repo` or `tag` selects the git model, `path` the local one) before validating, so a manifest error reports one shape instead of the errors of both; a manifest with neither source gets one error naming both shapes. Every manifest 0.12 accepted is still accepted.
- The node-entry rule (`kind='node' entries must not set 'data_module_name' or 'extras'`) now says where a node plugin declares its extras: at the manifest level.
- The Hypothesis strategies of both manifest models generate `extras`.
- `ModelCheckpointConfig.every_n_epochs` is `int | None` with default `None`: step-based (`every_n_train_steps`) and time-based (`train_time_interval`) checkpointing are expressible through the schema. With the old default of 1, Lightning rejected either of them ("should be mutually exclusive"); with all three unset it saves every epoch, as before.
- No wire change: the manifest still travels as JSON inside the unchanged `PluginManifest` proto message.
- Proto comment on `InitializeSessionRequest.search_paths`: later `SetSessionSearchPaths` calls are accepted and update the parent only; the parent resolves a relative `LoadPipelineWeights` path against its current search paths and forwards the absolute path to the child (cuvis-ai-core, cuvis-ai-core 0.18.0). The comment claimed such calls were rejected.

## 0.12.1 - 2026-10-01

- Simplification pass over `cuvis_ai_schemas/` (7 files, -169/+22 lines): no wire change, no field, `model_config` or class definition touched, and one validator (`Selector._validate_structure`) reads the merged `_REQUIRED_FIELDS` table instead of per-kind sets; every step ran the full test suite. Per area:
  - grpc conversions: the `_TAG_PY_TO_PROTO` and `_CATEGORY_PY_TO_PROTO` tables are comprehensions over `NodeTag` and `NodeCategory` instead of 71 hand-written lines. A member without a proto constant (stubs not regenerated yet) is left out of the table and maps to `UNSPECIFIED`, as before; the proto contract test reports the skew.
  - execution context: `Context.to_dict` is `dataclasses.asdict`.
  - node display: the style entry is spread into the display dict instead of being copied key by key.
  - pipeline config: `pathlib.Path` and `base._get_pb2` are imported at module level instead of inside `save_to_file`, `load_from_file` and `PipelineMetadata.to_proto`; the proto module itself is still loaded lazily by `_get_pb2`.
  - pipeline ports: `PortSpec.is_compatible_with` computes the dtype mismatch once for the tensor and the non-tensor case and returns the same message from one place.
  - training: `create_callbacks_from_config` builds the Lightning callbacks from `model_dump()` of each config (the config fields mirror the callback keyword arguments one to one; a future config field without a Lightning counterpart raises `TypeError` at construction instead of being dropped silently); the selector field tables collapse into `_REQUIRED_FIELDS`, which already listed exactly the fields each selector kind sets.

## 0.12.0 - 2026-09-07

- Added `PluginWeightEntry`: one model weight a plugin needs, pinned to a public Hugging Face mirror file (`repo_id`, 40-hex `revision`, 64-hex `sha256`, `size_bytes`) with its user-facing description (`display_name`, `summary` of at most 60 characters, `used_for`, `kind` `weights` | `trained_pipeline`, `license`, nullable `license_file`, `description`) and its selection contract (`selected_by`, `default`, `aliases`, `explicit_path_hparams`).
- Added `AuxFile` (`path`, `size_bytes`, `sha256`) for files fetched beside a weight's primary file at the same revision, such as a trained pipeline's yaml.
- Added `weights: list[PluginWeightEntry] = []` to the plugin manifest base; names and aliases share one namespace per manifest, `default` requires `selected_by`, and a `trained_pipeline` row carries neither.
- `write_plugin_manifest` writes `weights` after `capabilities` and omits the key when the list is empty, so manifests without weights come out byte-identical to 0.11.0.
- Hypothesis strategies for `AuxFile` and `PluginWeightEntry` join `MODEL_STRATEGIES`.
- No wire change: the manifest still travels as JSON inside the unchanged `PluginManifest` proto message.

## 0.11.0 - 2026-09-07

- Added three `pytorch_lightning.Trainer` passthrough fields to `TrainingConfig`: `limit_train_batches` and `limit_val_batches` (`int | float | None`, default `None`; an int is a batch count and must be `>= 0`, a float is a fraction of the loader and must be in `[0, 1]`), and `num_sanity_val_steps` (`int | None`, default `None`, `>= -1` where `-1` runs the whole validation set and `0` skips the sanity check). The two limits use strict member types, so `"8"` and `True` are rejected instead of being coerced to a count, and an int stays an int / a float stays a float across the JSON and dict round trips; that matters because Lightning reads `1` as one batch and `1.0` as the whole loader. All three are on the `_LIGHTNING_FIELDS` allowlist: `to_lightning_kwargs()` forwards them when set and drops them when `None`, so Lightning's own defaults apply unless a config opts in.
- Added `TrainingConfig.release_cuda_cache_on_validation` (`bool`, default `False`): an opt-in orchestration flag telling the training runtime to free cached CUDA memory around each validation pass. It is not a `pl.Trainer` keyword and is never forwarded by `to_lightning_kwargs()`; it costs a device synchronization per validation epoch, which is why it is off by default.
- Added a module-level `_ORCHESTRATION_FIELDS` frozenset in `cuvis_ai_schemas.training.config` naming every `TrainingConfig` field that is not a `pl.Trainer` keyword (`seed`, `optimizer`, `scheduler`, `callbacks`, `release_cuda_cache_on_validation`). Together with `_LIGHTNING_FIELDS` it partitions the model's fields, and the test suite asserts that partition (union equals `model_fields`, intersection empty), so a new field has to be filed on exactly one side. The training config still rides as JSON inside the unchanged `TrainingConfig` proto message; no stub regeneration and no wire change.

## 0.10.0 - 2026-08-25

- Added the profiling RPCs to the child `RunRuntime` service: `SetProfiling` and `GetProfilingSummary` now exist on both `CuvisAIService` and `RunRuntime`, reusing the existing request/response messages unchanged. Profiling state lives on the live pipeline, which the orchestrator parent never holds — without these RPCs the parent had nothing to forward profiling calls to, so profiling always failed with FAILED_PRECONDITION for child-hosted sessions. Regenerated the `cuvis_ai_pb2` stubs; additive and wire-compatible (`buf breaking` clean), no message or pydantic model changes.

## 0.9.0 - 2026-07-28

- Changed `DataSplitConfig.leakage_check` into a typed `constraints` list (breaking): new `ConstraintKind` StrEnum (`no_split_overlap` — the old train/val/test uid-disjointness check, `no_source_overlap` — no source file spans more than one stage, `no_train_anomalous` — no sample with a `category_id != 0` in train) plus `ConstraintSeverity` (`error` / `warn`) and a `Constraint` model; a duplicate-kind list fails validation. The schema default is an empty list ("no checks declared"); producers seed the authoring default via the new `default_constraints()` helper (`no_split_overlap@error` + `no_train_anomalous@warn`; per-kind defaults in `DEFAULT_CONSTRAINT_SEVERITY`). A `splits.json` carrying `leakage_check` now fails `extra="forbid"` validation — regenerate it.
- Added `RestoreTrainRunRequest.session_id` (optional, empty = server-created session): restore a trainrun into an existing session so plugin resolution can use that session's client-pushed catalog. This is the only way to restore a trainrun whose pipeline declares `plugins:` — the previous fresh-session-always behavior had an empty catalog by construction, so any plugin-referencing trainrun failed with "call LoadPlugin first" and no session existed to load plugins into. Additive and wire-compatible.
- Added cooperative training cancellation to the gRPC contract: a `StopTrain` RPC (`StopTrainRequest{session_id}` → `StopTrainResponse{accepted, message}`) on both `CuvisAIService` and `RunRuntime`, and a terminal `TRAIN_STATUS_CANCELLED = 4` value on `TrainStatus`. `StopTrain` registers a stop request that training honors at the next batch/node boundary; the terminal `CANCELLED` status is emitted on the active `Train` stream, and the stop flag stays set until the next `SetTrainRunConfig` so a stop issued between trainer phases also cancels the not-yet-started phase of the same run. Regenerated the `cuvis_ai_pb2` stubs; additive and wire-compatible (`buf breaking` clean), no pydantic model changes.
- Clarified the `SampleRef.label_id` docstring: it is an optional override of the COCO `image_id` for annotation lookup, and unset (the default) keys the annotation by index. Documentation only, no schema or wire change.

## 0.8.0 - 2026-07-14

- Folded `TrainerConfig` into `TrainingConfig` (breaking): deleted `cuvis_ai_schemas/training/trainer.py` and the `TrainerConfig` export; the 14 `pytorch_lightning.Trainer` keyword fields (`max_epochs`, `accelerator`, `devices`, `default_root_dir`, `precision`, `accumulate_grad_batches`, `enable_progress_bar`, `enable_checkpointing`, `log_every_n_steps`, `val_check_interval`, `check_val_every_n_epoch`, `gradient_clip_val`, `deterministic`, `benchmark`) plus `callbacks` now live flat on `TrainingConfig`. Removed the nested `trainer` field, the duplicated top-level `max_epochs` / `gradient_clip_val` / `accumulate_grad_batches` fields, the `_sync_trainer_fields` validator, and the dead `batch_size` / `num_workers` fields. A trainrun/training YAML or JSON with a `trainer:` / `batch_size` / `num_workers` key now fails `extra="forbid"` validation. The proto message name (`TrainingConfig`) is unchanged.
- Added `TrainingConfig.to_lightning_kwargs()`: returns the explicit allowlist of the 14 raw `pl.Trainer` keyword arguments (via `model_dump(include=..., exclude_none=True)`), excluding the orchestration fields (`seed`, `optimizer`, `scheduler`, `callbacks`) so they never reach `pl.Trainer(**kwargs)`.
- Bumped CI actions: `actions/checkout` v6 → v7, `actions/setup-python` v5 → v6, `codecov/codecov-action` v6 → v7. CI-only; no package or schema changes.

## 0.7.0 - 2026-06-23

- Added shared-memory tensor transport to the gRPC contract. `Tensor` now carries a `oneof payload`, so a tensor travels either inline (`bytes raw_data`, field 3, unchanged and wire-compatible) or by reference to a shared-memory block via the new `ShmRef` message (`name`, `byte_offset` (reserved, always 0), `byte_size`). Same-host producers and consumers can hand off large cubes without copying them through the gRPC channel; readers that only understand `raw_data` keep working because its field number is unchanged.
- Raised the `proto` extra floors to `grpcio>=1.76.0` / `grpcio-tools>=1.76.0` and regenerated the `cuvis_ai_pb2` stubs for the new `ShmRef` message and `Tensor.shm_ref` field.

## 0.6.0 - 2026-06-18

- Changed `torch` to a lazy, guarded import so the pure-pydantic surface imports without it: importing `PipelineConfig` (or anything from `cuvis_ai_schemas.pipeline`) no longer pulls in `torch`, restoring the minimal core-dependency promise. `PortSpec.is_compatible_with` imports `torch` on first call and raises a clear `cuvis-ai-schemas[torch]` install hint when the extra is absent; the public `PortSpec` / `DimensionResolver` / `InputPort` / `OutputPort` surface is unchanged.
- Added `cuvis_ai_schemas.testing` (new `[testing]` extra): a shipped home for Hypothesis strategies (`model_strategy`, the per-model factories, and the `MODEL_STRATEGIES` registry over `BaseSchemaModel` subclasses) and dependency-free round-trip assertions (`assert_dict_roundtrip` / `assert_json_roundtrip` / `assert_dict_json_roundtrip`), so downstream repos reuse one set of property-test helpers instead of reinventing them. Importing it without the extra raises a clear install hint.
- Changed `TrainingConfig` trainer-field syncing so the three overlapping fields (`max_epochs`, `gradient_clip_val`, `accumulate_grad_batches`) follow one uniform rule: an explicitly-set top-level value wins, including an explicit `gradient_clip_val=None`, which now clears a stale `trainer.gradient_clip_val` (previously the asymmetric special-case left it in place).
- Changed the plugin manifest schema to a "capabilities" family (breaking): collapsed `catalog.py` / `plugin/config.py` / `plugin/manifest.py` into `plugin/manifest_capabilities.py`; renamed `CatalogPortSpec` → `NodePortSpec`, `CatalogNodeEntry` → `PluginCapabilityEntry`, `CatalogPluginEntry` → `PluginCapabilities`, `PluginConfig` → `PluginManifest` (source variants `GitPluginSource` / `LocalPluginSource`), and `provides` → `capabilities`. A manifest is now one bare plugin with a required explicit `name` (never the filename), not a `{plugins: {<name>: ...}}` map; old-shape manifests fail validation. Module loaders are `load_plugin_manifest` + `write_plugin_manifest` (plural loader removed).
- Added `kind` / `data_module_name` / `extras` to `PluginCapabilityEntry`: `kind: node | data_module` (default `node`); a `data_module` entry declares a globally-unique `data_module_name` and may list pip `extras`, a `node` entry sets neither.
- Changed proto `LoadPlugins` → singular `LoadPlugin` and `PluginInfo.provides` → `capabilities` (breaking, regenerated stubs): one `LoadPlugin` registers one plugin (`config_bytes` is a single manifest, not a list); the response is singular (`registered_plugin` + `error`). `InitializeSession.resolved_plugins_json` stays a JSON list.
- Changed `DataConfig` to be module-agnostic (breaking): replaced the cu3s-specific fields (`cu3s_file_path`, `annotation_json_path`, `train_ids` / `val_ids` / `test_ids`, `train_split` / `val_split`, `shuffle`, `processing_mode`) with `{data_module, splits, batch_size, num_workers, params}`. `data_module` selects a registered DataModule by `DATA_MODULE_NAME`; module-specific arguments ride in `params`.
- Changed `DataSplitConfig` to composable selectors over an attributed sample universe (breaking): now `{splits_path, leakage_check, universe_hash, train/val/test/predict: list[Selector]}`. Added `SampleRef` (content-derived `uid`), `SelectorKind` (`files / file_indices / dir_indices / stems / glob / tag / categories / all / union / except / intersect`), and `Selector`. Stages union in order, empty `predict` means all samples; `leakage_check` (`error` / `warn` / `off`) guards train/val/test disjointness at setup. Replaces the flat `train_ids/val_ids/test_ids/predict_ids` id-lists.
- Changed `TrainRunConfig.pipeline` to a path reference, not an inline config (breaking): `PipelineConfig | None` → `str | None`, resolved relative to the trainrun file (a bare name resolves on the pipeline search path). Inline mappings and Hydra `@pipeline` compositions are rejected with a fix-it hint.
- Added `LoadPipelineRequest.data_module` (proto, additive): optional `string data_module = 3`, the data-module name, so the orchestrator resolves that module's plugin and pip extras when it composes the child env at `LoadPipeline`. Carries only the name, not a `DataConfig`.
- Changed `PipelineMetadata.cuvis_ai_version` to auto-stamp the installed version: it was a hardcoded `"0.1.0"`; `__version__` now derives from the installed distribution (`importlib.metadata` / setuptools-scm) and the field's `default_factory` stamps it, preserving an already-recorded value on load.
- Hardened internals with no public-API change: dropped two unreachable `OptimizerConfig` validators, de-duplicated the `ConnectionConfig` endpoint parsing, the `Selector` structure validator (now table-driven), and the manifest empty-string checks, and reorganised the test suite to mirror the package layout (run with `--import-mode=importlib`).

## 0.5.2 - 2026-06-10

- The `dep_compat` workflow now fetches the shared cuvis-ai-core audit script from `main` instead of a feature branch (since merged). The script ships on cuvis-ai-core's `main` and in every release tag from v0.7.0 onward, so the audit gate runs against a live, maintained ref and the latest floor rules. CI-only change; no package or schema changes.

## 0.5.1 - 2026-06-09

- `extensions/ui/node_display.is_plugin` now reads the registry's `loaded_plugin_nodes` attribute (was `plugin_registry`), matching cuvis-ai-core's renamed node-class map. The plugin pill is still driven purely by class-name membership; only the attribute name changed. Pairs with cuvis-ai-core's matching rename (core floors `cuvis-ai-schemas[proto]>=0.5.1`).

## 0.5.0 - 2026-06-08

- Added `PipelineConfig.plugins`: an optional `list[str]` of **bare plugin names**. The `_validate_plugins` validator rejects object / inline / tag-override entries and non-identifier names: a plugin is declared by name and resolves to a manifest yaml in the plugins directory.
- Added catalog models in new `cuvis_ai_schemas/catalog.py`: `CatalogPortSpec`, `CatalogNodeEntry` (fully-qualified `class_name`), and `CatalogPluginEntry` (`from_manifest_entry`): the static node catalog the server reads to populate the palette without importing any plugin Python. `dtype` is permissive (empty string = generic-tensor marker, mapped to `D_TYPE_UNSPECIFIED`); `category` / `tags` are plain strings so newer readers degrade gracefully. `CatalogNodeEntry.class_name` is validated as a fully-qualified dotted path of Python identifiers, so malformed forms such as `pkg.`, `.Node`, or `pkg..Node` are rejected on both the authoring and server-load paths.
- Added the plugin-config contract here so schemas is the single source of truth (cuvis-ai-core drops its fork): `_BasePluginConfig` gains an optional `package_name` author override, and `PluginConfig = GitPluginConfig | LocalPluginConfig` is exported. `provides` carries `CatalogNodeEntry` items directly, so the install list and the node catalog are the same list.
- **Breaking (proto):** renamed `LoadPluginsResponse.loaded_plugins` → `registered_plugins` (wire tag 1 retained). Reflects register-only `LoadPlugins` in cuvis-ai-core: entries are registered as catalog metadata, not installed; materialisation moves to `LoadPipeline` via the pipeline's `plugins:` field. Regenerated the Python stubs.
- Added an internal `RunRuntime` service section to `cuvis_ai.proto` (parent ↔ child runtime). Private `InitializeSession` hands the child its parent-owned session id, search paths, the resolved plugin dict, and FS paths; the parent forwards `LoadPipeline` / `LoadPipelineWeights` / `RestoreTrainRun` / `Inference` / `Train` / `CloseSession`, the persistence + introspection RPCs (`SavePipeline`, `SaveTrainRun`, `GetPipelineInputs` / `GetPipelineOutputs` / `GetPipelineVisualization`, `SetTrainRunConfig`, `GetTrainStatus`), `StopRun` (graceful cancel with a grace window), and `HealthCheck`. Reuses the public message types; the public `CuvisAIService` surface is untouched. Regenerated stubs via `buf generate`.
- **Breaking (proto):** a node port now maps to exactly one `PortSpec`. Added `bool variadic` to the `PortSpec` message, removed the `PortSpecList` message, and changed `NodeInfo.input_specs` / `NodeInfo.output_specs` from `map<string, PortSpecList>` to `map<string, PortSpec>`. Regenerated the Python stubs.
- Added `PortSpec.variadic` (default `False`) to the dataclass and `CatalogPortSpec.variadic`; `variadic` marks an *input* port for fan-in (the node receives a list) and is honored for input ports only. `extensions/ui/port_display.py` surfaces a `[Variadic]` tooltip tag.
- Changed `PortSpec.is_compatible_with` to take a single `PortSpec` (dropped the `PortSpec | list[PortSpec]` overload) and `CatalogNodeEntry.input_specs` / `output_specs` to `dict[str, CatalogPortSpec]`; removed the single-spec→list coercion.
- Collapsed plugin manifests so `provides` carries the node list directly (`class_name` = fully-qualified class), and restricted pipeline `plugins:` to bare manifest names.
- Tightened `ConnectionConfig` `source` / `target` validation to reject empty node or port segments (e.g. `.outputs.port` or `node.outputs.`), not just the wrong-arity case.
- Pinned dependency floors (`pydantic>=2.12.5`, `pyyaml>=6.0.3`; `uv.lock` in sync) and added a `dep_compat` workflow that audits the floors against the shared cuvis-ai-core audit script.

## 0.4.1 - 2026-05-04

- Widened `requires-python` from `<3.12` to `<3.14`; package now installs on Python 3.11, 3.12, and 3.13. No API or schema changes.
- Added Trove classifiers for Python 3.12 and 3.13.

## 0.4.0 - 2026-04-28

- Added `NodeCategory` proto enum (12 named values + `UNSPECIFIED`) capturing each node's exclusive graph role / execution contract (source, sink, transform, model, loss, metric, optimizer, scheduler, regularizer, runner, visualizer, control).
- Added `NodeTag` proto enum (~50 values, ID-range sub-namespaced into modality/task/lifecycle/properties/backend) for orthogonal axes a node can carry in any combination.
- Added `NodeInfo.icon_svg` (field 7, `bytes`), `NodeInfo.category` (field 8, `NodeCategory`), and `NodeInfo.tags` (field 9, `repeated NodeTag`); old `NodeInfo` payloads continue to deserialize cleanly under proto3 defaults.
- Added Python `NodeCategory` and `NodeTag` `StrEnum` mirrors at `cuvis_ai_schemas.enums`, with `NodeCategory.get_display_name()` returning the title-cased label.
- Added `cuvis_ai_schemas.extensions.ui.node_display` exposing `CATEGORY_STYLES`, `TAG_STYLES`, `resolve_display(node)`, and `is_plugin(node, registry)` as the canonical display module shared by the pipeline visualizer and the Qt UI palette.
- Added `cuvis_ai_schemas.grpc.conversions` with `node_category_to_proto` / `proto_to_node_category` and `node_tag_to_proto` / `proto_to_node_tag` helpers; unknown wire ints fall back to `UNSPECIFIED` (categories) or `None` (tags) for forward compatibility.
- Added 13 default monochrome SVG icons under `cuvis_ai_schemas/extensions/ui/icons/` (one per `NodeCategory` value), bundled into the wheel via a new `[tool.setuptools.package-data]` block.

## 0.3.0 - 2026-03-31

- Added per-node pipeline profiling transport with `SetProfiling` / `GetProfilingSummary` RPCs and `NodeProfilingStats`.
- Added optional `BoundingBox.object_id` transport for scheduled SAM3 bbox prompting while preserving `element_id` as the batch-element index.
- Changed discovery proto contracts to use canonical `pipeline_path` in `PipelineInfo` and `GetPipelineInfoRequest`, and explicit `resolved_path` for the concrete server-side file location, removing legacy `name`/`tags`/`has_weights` fields.
- Added explicit video-stream inputs to `InputBatch` (`mesu_index`, `rgb_image`, `frame_id`) and regenerated gRPC Python stubs.
- Removed top-level `PipelineConfig.name` in favor of metadata-backed naming and updated pipeline/base-model/proto consistency tests.
- Updated proto generation toolchain pins in `buf.gen.yaml`, protobuf dependency constraints in `pyproject.toml`, and GitHub Actions workflow dependencies for artifacts and Codecov.

## 0.2.0 - 2026-02-27

- Added `BaseSchemaModel` base class with unified serialization (`to_dict`, `from_dict`, `to_json`, `from_json`) and optional proto support via `__proto_message__`
- Added `-> Self` return type annotations on `BaseSchemaModel` classmethods (`from_dict`, `from_json`, `from_proto`)
- Added `create_callbacks_from_config()` utility for training callback instantiation (with guarded `pytorch_lightning` import)
- Added `Context.to_dict()` / `Context.from_dict()` and plugin serialization helpers
- Added `buf.yaml` and `buf.gen.yaml` for proto stub generation via `buf`
- Added breaking/lint rules to buf config
- Changed proto source location from `proto/cuvis_ai/` to `proto/cuvis_ai_schemas/` to match Python package namespace
- Changed all config models to inherit from `BaseSchemaModel`, removing 3 duplicate `_BaseConfig` classes
- Changed `NodeConfig`: renamed `id` → `name`, `params` → `hparams`, dropped `class` alias (now `class_name` only)
- Changed `ConnectionConfig`: replaced `from_node`/`from_port`/`to_node`/`to_port` fields with compact `source`/`target` dotted-path format (`"node.outputs.port"`)
- Changed `PipelineConfig` to fully typed Pydantic model with JSON-safe `save_to_file` serialization
- Fixed `Pipelinees` typo in proto source — renamed to `Pipelines` (message types, field names, and RPC method)
- Removed `VALIDATE` duplicate from `ExecutionStage` enum
- Removed obsolete `PipelineConfig.frozen_nodes` field
- Removed empty `discovery` module

## 0.1.4 - 2026-02-10

- Added changelog validation in release workflow
- Added security tooling: pip-audit, bandit, detect-secrets, cyclonedx-bom, pip-licenses
- Added CI security job with parallel pip-audit, detect-secrets, and bandit
- Added CI build-and-validate job with SBOM generation and license report
- Added Dependabot configuration for Python and GitHub Actions dependencies
- Added .secrets.baseline and bandit configuration
- Added version-tag sanity check in release workflow
- Added SBOM and license report attached to GitHub Releases
- Changed upload-artifact to v6 and download-artifact to v7 in release workflow
- Changed CI workflow with tags-ignore, concurrency control, and updated actions
- Changed release workflow to streamlined build-TestPyPI-PyPI-Release pipeline
- Changed license format to plain SPDX string for setuptools 77+
- Removed redundant License classifier superseded by SPDX field
- Removed dependency-groups section (twine moved to dev extras)

## 0.1.3 - 2026-02-07

- Added continuous integration workflow with test, typecheck, and lint
- Added Codecov integration with 80% coverage target
- Added README badges for PyPI, CI, codecov, license, and Python version
- Added PyPI metadata enhancements with keywords and classifiers
- Fixed pipeline port system with restored complete port compatibility checking
- Fixed CI branch triggers from develop to staging

## 0.1.2 - 2026-02-05

- Added automated CI/CD pipeline for PyPI releases via GitHub Actions
- Added tag-triggered release workflow for v*.*.* tags
- Added automated testing and type checking in CI
- Added TestPyPI publishing for pre-production verification
- Added production PyPI publishing with manual approval gate
- Added automatic GitHub Release creation with changelog extraction
- Added PyPI Trusted Publishing via OIDC
- Changed pytest to include coverage reporting
- Improved GitHub Release notes to parse CHANGELOG.md automatically
- Fixed workflow changelog extraction for version-specific release notes

## 0.1.0 - 2026-02-04

- Added initial release of cuvis-ai-schemas package
- Added pipeline structure schemas: PipelineConfig, NodeConfig, ConnectionConfig, PortSpec
- Added plugin system schemas: PluginManifest, GitPluginConfig, LocalPluginConfig
- Added training configuration schemas: TrainingConfig, DataConfig, OptimizerConfig
- Added execution context schemas: Context, ExecutionStage, Artifact, Metric
- Added discovery/metadata schemas: NodeInfo, PluginInfo, PipelineInfo
- Added gRPC proto definitions and generated Python stubs
- Added type conversion helpers for proto/Python interop
- Added UI extensions for port display with PortDisplaySpec and DTYPE_COLORS
- Added optional dependencies structure (proto, torch, numpy, lightning, full)
- Added comprehensive test suite with development tooling
- Added Pydantic validation, JSON/YAML/Proto serialization support
