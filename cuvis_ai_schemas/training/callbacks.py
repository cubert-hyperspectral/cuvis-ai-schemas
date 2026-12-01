"""Callback configuration schemas."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, ClassVar, Literal

from pydantic import Field, StrictFloat, model_validator

from cuvis_ai_schemas.base import BaseSchemaModel

EvaluationWeights = Literal["averaged", "live"]


class EarlyStoppingConfig(BaseSchemaModel):
    """Early stopping callback configuration."""

    monitor: str = Field(description="Metric to monitor")
    patience: int = Field(default=10, ge=1, description="Number of epochs to wait")
    mode: str = Field(default="min", description="min or max")
    min_delta: float = Field(default=0.0, ge=0.0, description="Minimum change to qualify")
    stopping_threshold: float | None = Field(
        default=None, description="Stop once monitored metric reaches this threshold"
    )
    verbose: bool = Field(default=True, description="Whether to log state changes")
    strict: bool = Field(default=True, description="Whether to crash if monitor is not found")
    check_finite: bool = Field(
        default=True, description="Stop when monitor becomes NaN or infinite"
    )
    divergence_threshold: float | None = Field(
        default=None,
        description="Stop training when monitor becomes worse than this threshold",
    )
    check_on_train_epoch_end: bool | None = Field(
        default=None,
        description="Whether to run early stopping at end of training epoch",
    )
    log_rank_zero_only: bool = Field(
        default=False, description="Log status only for rank 0 process"
    )


class ModelCheckpointConfig(BaseSchemaModel):
    """Model checkpoint callback configuration."""

    dirpath: str = Field(default="checkpoints", description="Directory to save checkpoints")
    filename: str | None = Field(default=None, description="Checkpoint filename pattern")
    monitor: str = Field(default="val_loss", description="Metric to monitor")
    mode: str = Field(default="min", description="min or max")
    save_top_k: int = Field(default=3, ge=-1, description="Save top k checkpoints (-1 for all)")
    every_n_epochs: int | None = Field(
        default=None,
        ge=1,
        description="Save every n epochs; None leaves the cadence to every_n_train_steps or "
        "train_time_interval (Lightning saves every epoch when all three are unset)",
    )
    save_last: bool | Literal["link"] | None = Field(
        default=False, description="Also save last checkpoint (or 'link' for symlink)"
    )
    auto_insert_metric_name: bool = Field(
        default=True, description="Automatically insert metric name into filename"
    )
    verbose: bool = Field(default=False, description="Verbosity mode")
    save_on_exception: bool = Field(
        default=False, description="Whether to save checkpoint when exception is raised"
    )
    save_weights_only: bool = Field(
        default=False,
        description="If True, only save model weights, not optimizer states",
    )
    every_n_train_steps: int | None = Field(
        default=None,
        description="How many training steps to wait before saving checkpoint",
    )
    train_time_interval: timedelta | None = Field(
        default=None, description="Checkpoints monitored at specified time interval"
    )
    save_on_train_epoch_end: bool | None = Field(
        default=None,
        description="Whether to run checkpointing at end of training epoch",
    )
    enable_version_counter: bool = Field(
        default=True, description="Whether to append version to existing file name"
    )


class LearningRateMonitorConfig(BaseSchemaModel):
    """Learning rate monitor callback configuration."""

    logging_interval: Literal["step", "epoch"] | None = Field(
        default="epoch", description="Log lr at 'epoch' or 'step'"
    )
    log_momentum: bool = Field(default=False, description="Log momentum values as well")
    log_weight_decay: bool = Field(default=False, description="Log weight decay values as well")


class EMAWeightAveragingConfig(BaseSchemaModel):
    """Keep a running exponential moving average of the trained weights.

    The optimizer only ever moves the live weights; a weight-averaging callback keeps
    a running average next to them and never feeds it back into training. Every float
    buffer of the pipeline is always averaged too, and the average lives on the
    model's device. Built by cuvis-ai-core, mirroring
    ``pytorch_lightning.callbacks.EMAWeightAveraging``'s arguments where their meaning
    matches.
    """

    decay: StrictFloat = Field(
        default=0.999,
        gt=0.0,
        le=1.0,
        description="Share of the previous average an update keeps, in (0, 1]. Mirrors "
        "Lightning's `decay`.",
    )
    update_every_n_steps: int = Field(
        default=1,
        ge=0,
        description="Update when the zero-based optimizer step index is a multiple of this; "
        "0 means no step updates (epoch-only averaging). Mirrors Lightning's "
        "`update_every_n_steps`.",
    )
    update_starting_at_step: int | None = Field(
        default=None,
        ge=0,
        description="First zero-based step index that may update; None allows every "
        "eligible step. Has no effect when update_every_n_steps is 0. Mirrors "
        "Lightning's `update_starting_at_step`.",
    )
    update_starting_at_epoch: int | None = Field(
        default=None,
        ge=0,
        description="None: no epoch-end updates. n: one extra update at every epoch end "
        "from epoch n on. Mirrors Lightning's `update_starting_at_epoch`.",
    )
    decay_warmup_tau: StrictFloat = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Warm-up time constant in updates: 0 disables the warm-up; otherwise "
        "the effective decay is `decay * (1 - exp(-updates / tau))`.",
    )
    evaluate_with: EvaluationWeights = Field(
        default="averaged",
        description="Which weights validation, test and the final model use.",
    )

    @model_validator(mode="after")
    def _check_some_update_can_run(self) -> EMAWeightAveragingConfig:
        """Refuse a config that would never update.

        `update_every_n_steps=0` with no epoch-end target runs no update at all, so
        `evaluate_with: averaged` would silently score the live weights.
        """
        if self.update_every_n_steps == 0 and self.update_starting_at_epoch is None:
            raise ValueError(
                "update_every_n_steps=0 with update_starting_at_epoch unset would never "
                "update the average; set update_starting_at_epoch or a positive "
                "update_every_n_steps"
            )
        return self


class CallbacksConfig(BaseSchemaModel):
    """Callbacks configuration."""

    __proto_message__: ClassVar[str] = "CallbacksConfig"

    checkpoint: ModelCheckpointConfig | None = Field(
        default=None,
        description="Model checkpoint configuration",
    )
    early_stopping: list[EarlyStoppingConfig] = Field(
        default_factory=list, description="Early stopping configuration(s)"
    )
    learning_rate_monitor: LearningRateMonitorConfig | None = Field(
        default=None, description="Learning rate monitor configuration"
    )
    ema_weight_averaging: EMAWeightAveragingConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Weight averaging configuration (optional). Unset trains without an average "
            "and is left out when the config is written, so a reader that predates the "
            "field still reads it. Built by cuvis-ai-core, not by "
            "create_callbacks_from_config."
        ),
    )


def create_callbacks_from_config(config: CallbacksConfig | None) -> list[Any]:
    """Create PyTorch Lightning callback instances from configuration.

    Requires pytorch_lightning to be installed (optional dependency). Builds
    ``EarlyStopping``, ``ModelCheckpoint`` and ``LearningRateMonitor`` only;
    ``ema_weight_averaging`` is built by cuvis-ai-core, which owns the callback class.
    """
    if config is None:
        return []

    try:
        from pytorch_lightning.callbacks import (
            EarlyStopping,
            LearningRateMonitor,
            ModelCheckpoint,
        )
    except ImportError as exc:
        raise ImportError(
            "pytorch_lightning is required for create_callbacks_from_config(). "
            "Install with: pip install pytorch-lightning"
        ) from exc

    # Each config's fields mirror its Lightning callback's keyword arguments 1:1; the
    # explicit field sets keep a subclass field or a computed field out of the constructor.
    callbacks: list[Any] = [
        EarlyStopping(**es_config.model_dump(include=set(EarlyStoppingConfig.model_fields)))
        for es_config in config.early_stopping
    ]
    if config.checkpoint is not None:
        callbacks.append(
            ModelCheckpoint(
                **config.checkpoint.model_dump(include=set(ModelCheckpointConfig.model_fields))
            )
        )
    if config.learning_rate_monitor is not None:
        callbacks.append(
            LearningRateMonitor(
                **config.learning_rate_monitor.model_dump(
                    include=set(LearningRateMonitorConfig.model_fields)
                )
            )
        )

    return callbacks


__all__ = [
    "EarlyStoppingConfig",
    "ModelCheckpointConfig",
    "LearningRateMonitorConfig",
    "EMAWeightAveragingConfig",
    "CallbacksConfig",
    "create_callbacks_from_config",
]
