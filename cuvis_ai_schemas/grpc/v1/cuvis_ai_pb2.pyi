from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ProcessingMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PROCESSING_MODE_UNSPECIFIED: _ClassVar[ProcessingMode]
    PROCESSING_MODE_RAW: _ClassVar[ProcessingMode]
    PROCESSING_MODE_REFLECTANCE: _ClassVar[ProcessingMode]
    PROCESSING_MODE_DARKSUBTRACT: _ClassVar[ProcessingMode]
    PROCESSING_MODE_SPECTRAL_RADIANCE: _ClassVar[ProcessingMode]

class ExecutionStage(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXECUTION_STAGE_UNSPECIFIED: _ClassVar[ExecutionStage]
    EXECUTION_STAGE_TRAIN: _ClassVar[ExecutionStage]
    EXECUTION_STAGE_VAL: _ClassVar[ExecutionStage]
    EXECUTION_STAGE_TEST: _ClassVar[ExecutionStage]
    EXECUTION_STAGE_INFERENCE: _ClassVar[ExecutionStage]

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    D_TYPE_UNSPECIFIED: _ClassVar[DType]
    D_TYPE_FLOAT32: _ClassVar[DType]
    D_TYPE_FLOAT64: _ClassVar[DType]
    D_TYPE_INT32: _ClassVar[DType]
    D_TYPE_INT64: _ClassVar[DType]
    D_TYPE_UINT8: _ClassVar[DType]
    D_TYPE_BOOL: _ClassVar[DType]
    D_TYPE_FLOAT16: _ClassVar[DType]
    D_TYPE_UINT16: _ClassVar[DType]

class TrainerType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TRAINER_TYPE_UNSPECIFIED: _ClassVar[TrainerType]
    TRAINER_TYPE_STATISTICAL: _ClassVar[TrainerType]
    TRAINER_TYPE_GRADIENT: _ClassVar[TrainerType]
    TRAINER_TYPE_CALIBRATION: _ClassVar[TrainerType]

class TrainStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TRAIN_STATUS_UNSPECIFIED: _ClassVar[TrainStatus]
    TRAIN_STATUS_RUNNING: _ClassVar[TrainStatus]
    TRAIN_STATUS_COMPLETE: _ClassVar[TrainStatus]
    TRAIN_STATUS_ERROR: _ClassVar[TrainStatus]
    TRAIN_STATUS_CANCELLED: _ClassVar[TrainStatus]

class TrainHook(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TRAIN_HOOK_UNSPECIFIED: _ClassVar[TrainHook]
    TRAIN_HOOK_FIT_START: _ClassVar[TrainHook]
    TRAIN_HOOK_EPOCH_END: _ClassVar[TrainHook]
    TRAIN_HOOK_VALIDATION_END: _ClassVar[TrainHook]
    TRAIN_HOOK_FIT_END: _ClassVar[TrainHook]
    TRAIN_HOOK_CHECKPOINT_RESTORED: _ClassVar[TrainHook]
    TRAIN_HOOK_CALIBRATION_START: _ClassVar[TrainHook]
    TRAIN_HOOK_CALIBRATION_PROGRESS: _ClassVar[TrainHook]
    TRAIN_HOOK_CALIBRATION_END: _ClassVar[TrainHook]
    TRAIN_HOOK_EVALUATION_START: _ClassVar[TrainHook]
    TRAIN_HOOK_EVALUATION_PROGRESS: _ClassVar[TrainHook]
    TRAIN_HOOK_EVALUATION_END: _ClassVar[TrainHook]
    TRAIN_HOOK_POST_FIT_END: _ClassVar[TrainHook]
    TRAIN_HOOK_STATISTICAL_NODE_START: _ClassVar[TrainHook]
    TRAIN_HOOK_STATISTICAL_PROGRESS: _ClassVar[TrainHook]
    TRAIN_HOOK_STATISTICAL_NODE_END: _ClassVar[TrainHook]
    TRAIN_HOOK_EPOCH_START: _ClassVar[TrainHook]
    TRAIN_HOOK_TRAIN_PROGRESS: _ClassVar[TrainHook]
    TRAIN_HOOK_VALIDATION_START: _ClassVar[TrainHook]
    TRAIN_HOOK_VALIDATION_PROGRESS: _ClassVar[TrainHook]

class EvaluationStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EVALUATION_STATUS_UNSPECIFIED: _ClassVar[EvaluationStatus]
    EVALUATION_STATUS_EVALUATED: _ClassVar[EvaluationStatus]
    EVALUATION_STATUS_NO_SPLIT: _ClassVar[EvaluationStatus]
    EVALUATION_STATUS_FAILED: _ClassVar[EvaluationStatus]

class CalibrationPhaseSkip(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CALIBRATION_PHASE_SKIP_UNSPECIFIED: _ClassVar[CalibrationPhaseSkip]
    CALIBRATION_PHASE_SKIP_NONE: _ClassVar[CalibrationPhaseSkip]
    CALIBRATION_PHASE_SKIP_NO_SPLIT: _ClassVar[CalibrationPhaseSkip]
    CALIBRATION_PHASE_SKIP_INFERENCE_FAILED: _ClassVar[CalibrationPhaseSkip]
    CALIBRATION_PHASE_SKIP_AMBIGUOUS_MASK: _ClassVar[CalibrationPhaseSkip]
    CALIBRATION_PHASE_SKIP_SINGLE_CLASS: _ClassVar[CalibrationPhaseSkip]

class DeciderCalibrationStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DECIDER_CALIBRATION_STATUS_UNSPECIFIED: _ClassVar[DeciderCalibrationStatus]
    DECIDER_CALIBRATION_STATUS_CALIBRATED: _ClassVar[DeciderCalibrationStatus]
    DECIDER_CALIBRATION_STATUS_SKIPPED: _ClassVar[DeciderCalibrationStatus]

class DeciderSkip(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DECIDER_SKIP_UNSPECIFIED: _ClassVar[DeciderSkip]
    DECIDER_SKIP_NONE: _ClassVar[DeciderSkip]
    DECIDER_SKIP_NOTHING_WIRED: _ClassVar[DeciderSkip]
    DECIDER_SKIP_NO_SCORES: _ClassVar[DeciderSkip]
    DECIDER_SKIP_CALIBRATE_FAILED: _ClassVar[DeciderSkip]
    DECIDER_SKIP_NO_REPORT: _ClassVar[DeciderSkip]

class PointType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    POINT_TYPE_UNSPECIFIED: _ClassVar[PointType]
    POINT_TYPE_POSITIVE: _ClassVar[PointType]
    POINT_TYPE_NEGATIVE: _ClassVar[PointType]
    POINT_TYPE_NEUTRAL: _ClassVar[PointType]

class NodeCategory(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NODE_CATEGORY_UNSPECIFIED: _ClassVar[NodeCategory]
    NODE_CATEGORY_SOURCE: _ClassVar[NodeCategory]
    NODE_CATEGORY_SINK: _ClassVar[NodeCategory]
    NODE_CATEGORY_TRANSFORM: _ClassVar[NodeCategory]
    NODE_CATEGORY_MODEL: _ClassVar[NodeCategory]
    NODE_CATEGORY_LOSS: _ClassVar[NodeCategory]
    NODE_CATEGORY_METRIC: _ClassVar[NodeCategory]
    NODE_CATEGORY_OPTIMIZER: _ClassVar[NodeCategory]
    NODE_CATEGORY_SCHEDULER: _ClassVar[NodeCategory]
    NODE_CATEGORY_REGULARIZER: _ClassVar[NodeCategory]
    NODE_CATEGORY_RUNNER: _ClassVar[NodeCategory]
    NODE_CATEGORY_VISUALIZER: _ClassVar[NodeCategory]
    NODE_CATEGORY_CONTROL: _ClassVar[NodeCategory]

class NodeTag(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NODE_TAG_UNSPECIFIED: _ClassVar[NodeTag]
    NODE_TAG_IMAGE: _ClassVar[NodeTag]
    NODE_TAG_VIDEO: _ClassVar[NodeTag]
    NODE_TAG_RGB: _ClassVar[NodeTag]
    NODE_TAG_MULTISPECTRAL: _ClassVar[NodeTag]
    NODE_TAG_HYPERSPECTRAL: _ClassVar[NodeTag]
    NODE_TAG_POINT_CLOUD: _ClassVar[NodeTag]
    NODE_TAG_DEPTH: _ClassVar[NodeTag]
    NODE_TAG_MASK: _ClassVar[NodeTag]
    NODE_TAG_BBOX: _ClassVar[NodeTag]
    NODE_TAG_KEYPOINTS: _ClassVar[NodeTag]
    NODE_TAG_TEXT: _ClassVar[NodeTag]
    NODE_TAG_AUDIO: _ClassVar[NodeTag]
    NODE_TAG_TABULAR: _ClassVar[NodeTag]
    NODE_TAG_TIME_SERIES: _ClassVar[NodeTag]
    NODE_TAG_METADATA: _ClassVar[NodeTag]
    NODE_TAG_EMBEDDING: _ClassVar[NodeTag]
    NODE_TAG_CLASSIFICATION: _ClassVar[NodeTag]
    NODE_TAG_SEGMENTATION: _ClassVar[NodeTag]
    NODE_TAG_DETECTION: _ClassVar[NodeTag]
    NODE_TAG_TRACKING: _ClassVar[NodeTag]
    NODE_TAG_REGRESSION: _ClassVar[NodeTag]
    NODE_TAG_GENERATION: _ClassVar[NodeTag]
    NODE_TAG_RECONSTRUCTION: _ClassVar[NodeTag]
    NODE_TAG_DENOISING: _ClassVar[NodeTag]
    NODE_TAG_UNMIXING: _ClassVar[NodeTag]
    NODE_TAG_DIM_REDUCTION: _ClassVar[NodeTag]
    NODE_TAG_CLUSTERING: _ClassVar[NodeTag]
    NODE_TAG_ANOMALY: _ClassVar[NodeTag]
    NODE_TAG_RETRIEVAL: _ClassVar[NodeTag]
    NODE_TAG_PREPROCESSING: _ClassVar[NodeTag]
    NODE_TAG_POSTPROCESSING: _ClassVar[NodeTag]
    NODE_TAG_AUGMENTATION: _ClassVar[NodeTag]
    NODE_TAG_CALIBRATION: _ClassVar[NodeTag]
    NODE_TAG_NORMALIZATION: _ClassVar[NodeTag]
    NODE_TAG_TRAINING: _ClassVar[NodeTag]
    NODE_TAG_EVALUATION: _ClassVar[NodeTag]
    NODE_TAG_INFERENCE: _ClassVar[NodeTag]
    NODE_TAG_LEARNABLE: _ClassVar[NodeTag]
    NODE_TAG_DIFFERENTIABLE: _ClassVar[NodeTag]
    NODE_TAG_STOCHASTIC: _ClassVar[NodeTag]
    NODE_TAG_INVERTIBLE: _ClassVar[NodeTag]
    NODE_TAG_STREAMING: _ClassVar[NodeTag]
    NODE_TAG_BATCHED: _ClassVar[NodeTag]
    NODE_TAG_STATEFUL: _ClassVar[NodeTag]
    NODE_TAG_TORCH: _ClassVar[NodeTag]
    NODE_TAG_NUMPY: _ClassVar[NodeTag]
    NODE_TAG_JAX: _ClassVar[NodeTag]
    NODE_TAG_ONNX: _ClassVar[NodeTag]

class NodeAvailability(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NODE_AVAILABILITY_UNSPECIFIED: _ClassVar[NodeAvailability]
    NODE_AVAILABILITY_AVAILABLE: _ClassVar[NodeAvailability]
    NODE_AVAILABILITY_NEEDS_ACCESS: _ClassVar[NodeAvailability]
PROCESSING_MODE_UNSPECIFIED: ProcessingMode
PROCESSING_MODE_RAW: ProcessingMode
PROCESSING_MODE_REFLECTANCE: ProcessingMode
PROCESSING_MODE_DARKSUBTRACT: ProcessingMode
PROCESSING_MODE_SPECTRAL_RADIANCE: ProcessingMode
EXECUTION_STAGE_UNSPECIFIED: ExecutionStage
EXECUTION_STAGE_TRAIN: ExecutionStage
EXECUTION_STAGE_VAL: ExecutionStage
EXECUTION_STAGE_TEST: ExecutionStage
EXECUTION_STAGE_INFERENCE: ExecutionStage
D_TYPE_UNSPECIFIED: DType
D_TYPE_FLOAT32: DType
D_TYPE_FLOAT64: DType
D_TYPE_INT32: DType
D_TYPE_INT64: DType
D_TYPE_UINT8: DType
D_TYPE_BOOL: DType
D_TYPE_FLOAT16: DType
D_TYPE_UINT16: DType
TRAINER_TYPE_UNSPECIFIED: TrainerType
TRAINER_TYPE_STATISTICAL: TrainerType
TRAINER_TYPE_GRADIENT: TrainerType
TRAINER_TYPE_CALIBRATION: TrainerType
TRAIN_STATUS_UNSPECIFIED: TrainStatus
TRAIN_STATUS_RUNNING: TrainStatus
TRAIN_STATUS_COMPLETE: TrainStatus
TRAIN_STATUS_ERROR: TrainStatus
TRAIN_STATUS_CANCELLED: TrainStatus
TRAIN_HOOK_UNSPECIFIED: TrainHook
TRAIN_HOOK_FIT_START: TrainHook
TRAIN_HOOK_EPOCH_END: TrainHook
TRAIN_HOOK_VALIDATION_END: TrainHook
TRAIN_HOOK_FIT_END: TrainHook
TRAIN_HOOK_CHECKPOINT_RESTORED: TrainHook
TRAIN_HOOK_CALIBRATION_START: TrainHook
TRAIN_HOOK_CALIBRATION_PROGRESS: TrainHook
TRAIN_HOOK_CALIBRATION_END: TrainHook
TRAIN_HOOK_EVALUATION_START: TrainHook
TRAIN_HOOK_EVALUATION_PROGRESS: TrainHook
TRAIN_HOOK_EVALUATION_END: TrainHook
TRAIN_HOOK_POST_FIT_END: TrainHook
TRAIN_HOOK_STATISTICAL_NODE_START: TrainHook
TRAIN_HOOK_STATISTICAL_PROGRESS: TrainHook
TRAIN_HOOK_STATISTICAL_NODE_END: TrainHook
TRAIN_HOOK_EPOCH_START: TrainHook
TRAIN_HOOK_TRAIN_PROGRESS: TrainHook
TRAIN_HOOK_VALIDATION_START: TrainHook
TRAIN_HOOK_VALIDATION_PROGRESS: TrainHook
EVALUATION_STATUS_UNSPECIFIED: EvaluationStatus
EVALUATION_STATUS_EVALUATED: EvaluationStatus
EVALUATION_STATUS_NO_SPLIT: EvaluationStatus
EVALUATION_STATUS_FAILED: EvaluationStatus
CALIBRATION_PHASE_SKIP_UNSPECIFIED: CalibrationPhaseSkip
CALIBRATION_PHASE_SKIP_NONE: CalibrationPhaseSkip
CALIBRATION_PHASE_SKIP_NO_SPLIT: CalibrationPhaseSkip
CALIBRATION_PHASE_SKIP_INFERENCE_FAILED: CalibrationPhaseSkip
CALIBRATION_PHASE_SKIP_AMBIGUOUS_MASK: CalibrationPhaseSkip
CALIBRATION_PHASE_SKIP_SINGLE_CLASS: CalibrationPhaseSkip
DECIDER_CALIBRATION_STATUS_UNSPECIFIED: DeciderCalibrationStatus
DECIDER_CALIBRATION_STATUS_CALIBRATED: DeciderCalibrationStatus
DECIDER_CALIBRATION_STATUS_SKIPPED: DeciderCalibrationStatus
DECIDER_SKIP_UNSPECIFIED: DeciderSkip
DECIDER_SKIP_NONE: DeciderSkip
DECIDER_SKIP_NOTHING_WIRED: DeciderSkip
DECIDER_SKIP_NO_SCORES: DeciderSkip
DECIDER_SKIP_CALIBRATE_FAILED: DeciderSkip
DECIDER_SKIP_NO_REPORT: DeciderSkip
POINT_TYPE_UNSPECIFIED: PointType
POINT_TYPE_POSITIVE: PointType
POINT_TYPE_NEGATIVE: PointType
POINT_TYPE_NEUTRAL: PointType
NODE_CATEGORY_UNSPECIFIED: NodeCategory
NODE_CATEGORY_SOURCE: NodeCategory
NODE_CATEGORY_SINK: NodeCategory
NODE_CATEGORY_TRANSFORM: NodeCategory
NODE_CATEGORY_MODEL: NodeCategory
NODE_CATEGORY_LOSS: NodeCategory
NODE_CATEGORY_METRIC: NodeCategory
NODE_CATEGORY_OPTIMIZER: NodeCategory
NODE_CATEGORY_SCHEDULER: NodeCategory
NODE_CATEGORY_REGULARIZER: NodeCategory
NODE_CATEGORY_RUNNER: NodeCategory
NODE_CATEGORY_VISUALIZER: NodeCategory
NODE_CATEGORY_CONTROL: NodeCategory
NODE_TAG_UNSPECIFIED: NodeTag
NODE_TAG_IMAGE: NodeTag
NODE_TAG_VIDEO: NodeTag
NODE_TAG_RGB: NodeTag
NODE_TAG_MULTISPECTRAL: NodeTag
NODE_TAG_HYPERSPECTRAL: NodeTag
NODE_TAG_POINT_CLOUD: NodeTag
NODE_TAG_DEPTH: NodeTag
NODE_TAG_MASK: NodeTag
NODE_TAG_BBOX: NodeTag
NODE_TAG_KEYPOINTS: NodeTag
NODE_TAG_TEXT: NodeTag
NODE_TAG_AUDIO: NodeTag
NODE_TAG_TABULAR: NodeTag
NODE_TAG_TIME_SERIES: NodeTag
NODE_TAG_METADATA: NodeTag
NODE_TAG_EMBEDDING: NodeTag
NODE_TAG_CLASSIFICATION: NodeTag
NODE_TAG_SEGMENTATION: NodeTag
NODE_TAG_DETECTION: NodeTag
NODE_TAG_TRACKING: NodeTag
NODE_TAG_REGRESSION: NodeTag
NODE_TAG_GENERATION: NodeTag
NODE_TAG_RECONSTRUCTION: NodeTag
NODE_TAG_DENOISING: NodeTag
NODE_TAG_UNMIXING: NodeTag
NODE_TAG_DIM_REDUCTION: NodeTag
NODE_TAG_CLUSTERING: NodeTag
NODE_TAG_ANOMALY: NodeTag
NODE_TAG_RETRIEVAL: NodeTag
NODE_TAG_PREPROCESSING: NodeTag
NODE_TAG_POSTPROCESSING: NodeTag
NODE_TAG_AUGMENTATION: NodeTag
NODE_TAG_CALIBRATION: NodeTag
NODE_TAG_NORMALIZATION: NodeTag
NODE_TAG_TRAINING: NodeTag
NODE_TAG_EVALUATION: NodeTag
NODE_TAG_INFERENCE: NodeTag
NODE_TAG_LEARNABLE: NodeTag
NODE_TAG_DIFFERENTIABLE: NodeTag
NODE_TAG_STOCHASTIC: NodeTag
NODE_TAG_INVERTIBLE: NodeTag
NODE_TAG_STREAMING: NodeTag
NODE_TAG_BATCHED: NodeTag
NODE_TAG_STATEFUL: NodeTag
NODE_TAG_TORCH: NodeTag
NODE_TAG_NUMPY: NodeTag
NODE_TAG_JAX: NodeTag
NODE_TAG_ONNX: NodeTag
NODE_AVAILABILITY_UNSPECIFIED: NodeAvailability
NODE_AVAILABILITY_AVAILABLE: NodeAvailability
NODE_AVAILABILITY_NEEDS_ACCESS: NodeAvailability

class ShmRef(_message.Message):
    __slots__ = ("name", "byte_offset", "byte_size")
    NAME_FIELD_NUMBER: _ClassVar[int]
    BYTE_OFFSET_FIELD_NUMBER: _ClassVar[int]
    BYTE_SIZE_FIELD_NUMBER: _ClassVar[int]
    name: str
    byte_offset: int
    byte_size: int
    def __init__(self, name: _Optional[str] = ..., byte_offset: _Optional[int] = ..., byte_size: _Optional[int] = ...) -> None: ...

class Tensor(_message.Message):
    __slots__ = ("shape", "dtype", "raw_data", "shm_ref")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    RAW_DATA_FIELD_NUMBER: _ClassVar[int]
    SHM_REF_FIELD_NUMBER: _ClassVar[int]
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: DType
    raw_data: bytes
    shm_ref: ShmRef
    def __init__(self, shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[_Union[DType, str]] = ..., raw_data: _Optional[bytes] = ..., shm_ref: _Optional[_Union[ShmRef, _Mapping]] = ...) -> None: ...

class Context(_message.Message):
    __slots__ = ("stage", "epoch", "batch_idx", "global_step")
    STAGE_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    BATCH_IDX_FIELD_NUMBER: _ClassVar[int]
    GLOBAL_STEP_FIELD_NUMBER: _ClassVar[int]
    stage: ExecutionStage
    epoch: int
    batch_idx: int
    global_step: int
    def __init__(self, stage: _Optional[_Union[ExecutionStage, str]] = ..., epoch: _Optional[int] = ..., batch_idx: _Optional[int] = ..., global_step: _Optional[int] = ...) -> None: ...

class PipelineConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class DataConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class OptimizerConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class SchedulerConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class CallbacksConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class PipelineMetadata(_message.Message):
    __slots__ = ("name", "description", "created", "cuvis_ai_version", "tags", "author")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    CREATED_FIELD_NUMBER: _ClassVar[int]
    CUVIS_AI_VERSION_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    AUTHOR_FIELD_NUMBER: _ClassVar[int]
    name: str
    description: str
    created: str
    cuvis_ai_version: str
    tags: _containers.RepeatedScalarFieldContainer[str]
    author: str
    def __init__(self, name: _Optional[str] = ..., description: _Optional[str] = ..., created: _Optional[str] = ..., cuvis_ai_version: _Optional[str] = ..., tags: _Optional[_Iterable[str]] = ..., author: _Optional[str] = ...) -> None: ...

class PipelineInfo(_message.Message):
    __slots__ = ("pipeline_path", "resolved_path", "metadata", "weights_path", "yaml_content")
    PIPELINE_PATH_FIELD_NUMBER: _ClassVar[int]
    RESOLVED_PATH_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    YAML_CONTENT_FIELD_NUMBER: _ClassVar[int]
    pipeline_path: str
    resolved_path: str
    metadata: PipelineMetadata
    weights_path: str
    yaml_content: str
    def __init__(self, pipeline_path: _Optional[str] = ..., resolved_path: _Optional[str] = ..., metadata: _Optional[_Union[PipelineMetadata, _Mapping]] = ..., weights_path: _Optional[str] = ..., yaml_content: _Optional[str] = ...) -> None: ...

class TrainingConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class TrainRunConfig(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class BoundingBox(_message.Message):
    __slots__ = ("element_id", "x_min", "y_min", "x_max", "y_max", "object_id")
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    X_MIN_FIELD_NUMBER: _ClassVar[int]
    Y_MIN_FIELD_NUMBER: _ClassVar[int]
    X_MAX_FIELD_NUMBER: _ClassVar[int]
    Y_MAX_FIELD_NUMBER: _ClassVar[int]
    OBJECT_ID_FIELD_NUMBER: _ClassVar[int]
    element_id: int
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    object_id: int
    def __init__(self, element_id: _Optional[int] = ..., x_min: _Optional[float] = ..., y_min: _Optional[float] = ..., x_max: _Optional[float] = ..., y_max: _Optional[float] = ..., object_id: _Optional[int] = ...) -> None: ...

class BoundingBoxes(_message.Message):
    __slots__ = ("boxes",)
    BOXES_FIELD_NUMBER: _ClassVar[int]
    boxes: _containers.RepeatedCompositeFieldContainer[BoundingBox]
    def __init__(self, boxes: _Optional[_Iterable[_Union[BoundingBox, _Mapping]]] = ...) -> None: ...

class Point(_message.Message):
    __slots__ = ("element_id", "x", "y", "type")
    ELEMENT_ID_FIELD_NUMBER: _ClassVar[int]
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    element_id: int
    x: float
    y: float
    type: PointType
    def __init__(self, element_id: _Optional[int] = ..., x: _Optional[float] = ..., y: _Optional[float] = ..., type: _Optional[_Union[PointType, str]] = ...) -> None: ...

class Points(_message.Message):
    __slots__ = ("points",)
    POINTS_FIELD_NUMBER: _ClassVar[int]
    points: _containers.RepeatedCompositeFieldContainer[Point]
    def __init__(self, points: _Optional[_Iterable[_Union[Point, _Mapping]]] = ...) -> None: ...

class InputBatch(_message.Message):
    __slots__ = ("wavelengths", "cube", "mask", "bboxes", "points", "text_prompt", "extra_inputs", "mesu_index", "rgb_image", "frame_id")
    class ExtraInputsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: Tensor
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...
    WAVELENGTHS_FIELD_NUMBER: _ClassVar[int]
    CUBE_FIELD_NUMBER: _ClassVar[int]
    MASK_FIELD_NUMBER: _ClassVar[int]
    BBOXES_FIELD_NUMBER: _ClassVar[int]
    POINTS_FIELD_NUMBER: _ClassVar[int]
    TEXT_PROMPT_FIELD_NUMBER: _ClassVar[int]
    EXTRA_INPUTS_FIELD_NUMBER: _ClassVar[int]
    MESU_INDEX_FIELD_NUMBER: _ClassVar[int]
    RGB_IMAGE_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    wavelengths: Tensor
    cube: Tensor
    mask: Tensor
    bboxes: BoundingBoxes
    points: Points
    text_prompt: str
    extra_inputs: _containers.MessageMap[str, Tensor]
    mesu_index: Tensor
    rgb_image: Tensor
    frame_id: Tensor
    def __init__(self, wavelengths: _Optional[_Union[Tensor, _Mapping]] = ..., cube: _Optional[_Union[Tensor, _Mapping]] = ..., mask: _Optional[_Union[Tensor, _Mapping]] = ..., bboxes: _Optional[_Union[BoundingBoxes, _Mapping]] = ..., points: _Optional[_Union[Points, _Mapping]] = ..., text_prompt: _Optional[str] = ..., extra_inputs: _Optional[_Mapping[str, Tensor]] = ..., mesu_index: _Optional[_Union[Tensor, _Mapping]] = ..., rgb_image: _Optional[_Union[Tensor, _Mapping]] = ..., frame_id: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...

class TensorSpec(_message.Message):
    __slots__ = ("name", "shape", "dtype", "required")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    REQUIRED_FIELD_NUMBER: _ClassVar[int]
    name: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: DType
    required: bool
    def __init__(self, name: _Optional[str] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[_Union[DType, str]] = ..., required: bool = ...) -> None: ...

class TrainResponse(_message.Message):
    __slots__ = ("context", "losses", "metrics", "status", "message", "event")
    class LossesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    class MetricsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    LOSSES_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    EVENT_FIELD_NUMBER: _ClassVar[int]
    context: Context
    losses: _containers.ScalarMap[str, float]
    metrics: _containers.ScalarMap[str, float]
    status: TrainStatus
    message: str
    event: TrainEvent
    def __init__(self, context: _Optional[_Union[Context, _Mapping]] = ..., losses: _Optional[_Mapping[str, float]] = ..., metrics: _Optional[_Mapping[str, float]] = ..., status: _Optional[_Union[TrainStatus, str]] = ..., message: _Optional[str] = ..., event: _Optional[_Union[TrainEvent, _Mapping]] = ...) -> None: ...

class TrainEvent(_message.Message):
    __slots__ = ("hook", "split", "progress", "checkpoint", "calibration", "evaluation", "calibration_pending", "epochs", "node")
    HOOK_FIELD_NUMBER: _ClassVar[int]
    SPLIT_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    CALIBRATION_FIELD_NUMBER: _ClassVar[int]
    EVALUATION_FIELD_NUMBER: _ClassVar[int]
    CALIBRATION_PENDING_FIELD_NUMBER: _ClassVar[int]
    EPOCHS_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    hook: TrainHook
    split: ExecutionStage
    progress: FrameProgress
    checkpoint: CheckpointRestored
    calibration: CalibrationOutcome
    evaluation: EvaluationOutcome
    calibration_pending: bool
    epochs: EpochProgress
    node: str
    def __init__(self, hook: _Optional[_Union[TrainHook, str]] = ..., split: _Optional[_Union[ExecutionStage, str]] = ..., progress: _Optional[_Union[FrameProgress, _Mapping]] = ..., checkpoint: _Optional[_Union[CheckpointRestored, _Mapping]] = ..., calibration: _Optional[_Union[CalibrationOutcome, _Mapping]] = ..., evaluation: _Optional[_Union[EvaluationOutcome, _Mapping]] = ..., calibration_pending: bool = ..., epochs: _Optional[_Union[EpochProgress, _Mapping]] = ..., node: _Optional[str] = ...) -> None: ...

class FrameProgress(_message.Message):
    __slots__ = ("done", "total")
    DONE_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    done: int
    total: int
    def __init__(self, done: _Optional[int] = ..., total: _Optional[int] = ...) -> None: ...

class EpochProgress(_message.Message):
    __slots__ = ("current", "total")
    CURRENT_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    current: int
    total: int
    def __init__(self, current: _Optional[int] = ..., total: _Optional[int] = ...) -> None: ...

class CheckpointRestored(_message.Message):
    __slots__ = ("restored", "path", "epoch", "monitor", "score", "reason")
    RESTORED_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    MONITOR_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    restored: bool
    path: str
    epoch: int
    monitor: str
    score: float
    reason: str
    def __init__(self, restored: bool = ..., path: _Optional[str] = ..., epoch: _Optional[int] = ..., monitor: _Optional[str] = ..., score: _Optional[float] = ..., reason: _Optional[str] = ...) -> None: ...

class ThresholdChange(_message.Message):
    __slots__ = ("before", "after")
    BEFORE_FIELD_NUMBER: _ClassVar[int]
    AFTER_FIELD_NUMBER: _ClassVar[int]
    before: float
    after: float
    def __init__(self, before: _Optional[float] = ..., after: _Optional[float] = ...) -> None: ...

class DeciderCalibration(_message.Message):
    __slots__ = ("name", "class_name", "status", "skip", "skip_detail", "thresholds", "metrics", "thresholds_present")
    class ThresholdsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: ThresholdChange
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[ThresholdChange, _Mapping]] = ...) -> None: ...
    class MetricsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    NAME_FIELD_NUMBER: _ClassVar[int]
    CLASS_NAME_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    SKIP_FIELD_NUMBER: _ClassVar[int]
    SKIP_DETAIL_FIELD_NUMBER: _ClassVar[int]
    THRESHOLDS_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    THRESHOLDS_PRESENT_FIELD_NUMBER: _ClassVar[int]
    name: str
    class_name: str
    status: DeciderCalibrationStatus
    skip: DeciderSkip
    skip_detail: str
    thresholds: _containers.MessageMap[str, ThresholdChange]
    metrics: _containers.ScalarMap[str, float]
    thresholds_present: bool
    def __init__(self, name: _Optional[str] = ..., class_name: _Optional[str] = ..., status: _Optional[_Union[DeciderCalibrationStatus, str]] = ..., skip: _Optional[_Union[DeciderSkip, str]] = ..., skip_detail: _Optional[str] = ..., thresholds: _Optional[_Mapping[str, ThresholdChange]] = ..., metrics: _Optional[_Mapping[str, float]] = ..., thresholds_present: bool = ...) -> None: ...

class CalibrationOutcome(_message.Message):
    __slots__ = ("split", "applicable", "phase_skip", "phase_detail", "frames", "anomalous_frames", "deciders")
    SPLIT_FIELD_NUMBER: _ClassVar[int]
    APPLICABLE_FIELD_NUMBER: _ClassVar[int]
    PHASE_SKIP_FIELD_NUMBER: _ClassVar[int]
    PHASE_DETAIL_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    ANOMALOUS_FRAMES_FIELD_NUMBER: _ClassVar[int]
    DECIDERS_FIELD_NUMBER: _ClassVar[int]
    split: ExecutionStage
    applicable: bool
    phase_skip: CalibrationPhaseSkip
    phase_detail: str
    frames: int
    anomalous_frames: int
    deciders: _containers.RepeatedCompositeFieldContainer[DeciderCalibration]
    def __init__(self, split: _Optional[_Union[ExecutionStage, str]] = ..., applicable: bool = ..., phase_skip: _Optional[_Union[CalibrationPhaseSkip, str]] = ..., phase_detail: _Optional[str] = ..., frames: _Optional[int] = ..., anomalous_frames: _Optional[int] = ..., deciders: _Optional[_Iterable[_Union[DeciderCalibration, _Mapping]]] = ...) -> None: ...

class EvaluationOutcome(_message.Message):
    __slots__ = ("split", "status", "frames", "metrics", "error")
    class MetricsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    SPLIT_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    split: ExecutionStage
    status: EvaluationStatus
    frames: int
    metrics: _containers.ScalarMap[str, float]
    error: str
    def __init__(self, split: _Optional[_Union[ExecutionStage, str]] = ..., status: _Optional[_Union[EvaluationStatus, str]] = ..., frames: _Optional[int] = ..., metrics: _Optional[_Mapping[str, float]] = ..., error: _Optional[str] = ...) -> None: ...

class ParamSpec(_message.Message):
    __slots__ = ("name", "type", "required", "default_value", "description", "validation")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    REQUIRED_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_VALUE_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    VALIDATION_FIELD_NUMBER: _ClassVar[int]
    name: str
    type: str
    required: bool
    default_value: str
    description: str
    validation: str
    def __init__(self, name: _Optional[str] = ..., type: _Optional[str] = ..., required: bool = ..., default_value: _Optional[str] = ..., description: _Optional[str] = ..., validation: _Optional[str] = ...) -> None: ...

class CallbackTypeInfo(_message.Message):
    __slots__ = ("type", "description", "parameters")
    TYPE_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    type: str
    description: str
    parameters: _containers.RepeatedCompositeFieldContainer[ParamSpec]
    def __init__(self, type: _Optional[str] = ..., description: _Optional[str] = ..., parameters: _Optional[_Iterable[_Union[ParamSpec, _Mapping]]] = ...) -> None: ...

class OptimizerParamsSchema(_message.Message):
    __slots__ = ("parameters",)
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    parameters: _containers.RepeatedCompositeFieldContainer[ParamSpec]
    def __init__(self, parameters: _Optional[_Iterable[_Union[ParamSpec, _Mapping]]] = ...) -> None: ...

class SchedulerParamsSchema(_message.Message):
    __slots__ = ("parameters",)
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    parameters: _containers.RepeatedCompositeFieldContainer[ParamSpec]
    def __init__(self, parameters: _Optional[_Iterable[_Union[ParamSpec, _Mapping]]] = ...) -> None: ...

class ListAvailablePipelinesRequest(_message.Message):
    __slots__ = ("filter_tag",)
    FILTER_TAG_FIELD_NUMBER: _ClassVar[int]
    filter_tag: str
    def __init__(self, filter_tag: _Optional[str] = ...) -> None: ...

class ListAvailablePipelinesResponse(_message.Message):
    __slots__ = ("pipelines",)
    PIPELINES_FIELD_NUMBER: _ClassVar[int]
    pipelines: _containers.RepeatedCompositeFieldContainer[PipelineInfo]
    def __init__(self, pipelines: _Optional[_Iterable[_Union[PipelineInfo, _Mapping]]] = ...) -> None: ...

class GetPipelineInfoRequest(_message.Message):
    __slots__ = ("pipeline_path",)
    PIPELINE_PATH_FIELD_NUMBER: _ClassVar[int]
    pipeline_path: str
    def __init__(self, pipeline_path: _Optional[str] = ...) -> None: ...

class GetPipelineInfoResponse(_message.Message):
    __slots__ = ("pipeline_info",)
    PIPELINE_INFO_FIELD_NUMBER: _ClassVar[int]
    pipeline_info: PipelineInfo
    def __init__(self, pipeline_info: _Optional[_Union[PipelineInfo, _Mapping]] = ...) -> None: ...

class CreateSessionRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class CreateSessionResponse(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class SetSessionSearchPathsRequest(_message.Message):
    __slots__ = ("session_id", "search_paths", "append")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SEARCH_PATHS_FIELD_NUMBER: _ClassVar[int]
    APPEND_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    search_paths: _containers.RepeatedScalarFieldContainer[str]
    append: bool
    def __init__(self, session_id: _Optional[str] = ..., search_paths: _Optional[_Iterable[str]] = ..., append: bool = ...) -> None: ...

class SetSessionSearchPathsResponse(_message.Message):
    __slots__ = ("success", "current_paths", "rejected_paths")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    CURRENT_PATHS_FIELD_NUMBER: _ClassVar[int]
    REJECTED_PATHS_FIELD_NUMBER: _ClassVar[int]
    success: bool
    current_paths: _containers.RepeatedScalarFieldContainer[str]
    rejected_paths: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, success: bool = ..., current_paths: _Optional[_Iterable[str]] = ..., rejected_paths: _Optional[_Iterable[str]] = ...) -> None: ...

class CloseSessionRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class CloseSessionResponse(_message.Message):
    __slots__ = ("success",)
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    success: bool
    def __init__(self, success: bool = ...) -> None: ...

class ResolveConfigRequest(_message.Message):
    __slots__ = ("session_id", "config_type", "path", "overrides")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    CONFIG_TYPE_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    OVERRIDES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    config_type: str
    path: str
    overrides: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, session_id: _Optional[str] = ..., config_type: _Optional[str] = ..., path: _Optional[str] = ..., overrides: _Optional[_Iterable[str]] = ...) -> None: ...

class ResolveConfigResponse(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class GetParameterSchemaRequest(_message.Message):
    __slots__ = ("config_type",)
    CONFIG_TYPE_FIELD_NUMBER: _ClassVar[int]
    config_type: str
    def __init__(self, config_type: _Optional[str] = ...) -> None: ...

class GetParameterSchemaResponse(_message.Message):
    __slots__ = ("json_schema",)
    JSON_SCHEMA_FIELD_NUMBER: _ClassVar[int]
    json_schema: str
    def __init__(self, json_schema: _Optional[str] = ...) -> None: ...

class ValidateConfigRequest(_message.Message):
    __slots__ = ("config_type", "config_bytes")
    CONFIG_TYPE_FIELD_NUMBER: _ClassVar[int]
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_type: str
    config_bytes: bytes
    def __init__(self, config_type: _Optional[str] = ..., config_bytes: _Optional[bytes] = ...) -> None: ...

class ValidateConfigResponse(_message.Message):
    __slots__ = ("valid", "errors", "warnings")
    VALID_FIELD_NUMBER: _ClassVar[int]
    ERRORS_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    valid: bool
    errors: _containers.RepeatedScalarFieldContainer[str]
    warnings: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, valid: bool = ..., errors: _Optional[_Iterable[str]] = ..., warnings: _Optional[_Iterable[str]] = ...) -> None: ...

class LoadPipelineWeightsRequest(_message.Message):
    __slots__ = ("session_id", "weights_path", "weights_bytes", "strict")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_BYTES_FIELD_NUMBER: _ClassVar[int]
    STRICT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    weights_path: str
    weights_bytes: bytes
    strict: bool
    def __init__(self, session_id: _Optional[str] = ..., weights_path: _Optional[str] = ..., weights_bytes: _Optional[bytes] = ..., strict: bool = ...) -> None: ...

class LoadPipelineWeightsResponse(_message.Message):
    __slots__ = ("success", "resolved_path")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    RESOLVED_PATH_FIELD_NUMBER: _ClassVar[int]
    success: bool
    resolved_path: str
    def __init__(self, success: bool = ..., resolved_path: _Optional[str] = ...) -> None: ...

class SetTrainRunConfigRequest(_message.Message):
    __slots__ = ("session_id", "config")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    CONFIG_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    config: TrainRunConfig
    def __init__(self, session_id: _Optional[str] = ..., config: _Optional[_Union[TrainRunConfig, _Mapping]] = ...) -> None: ...

class SetTrainRunConfigResponse(_message.Message):
    __slots__ = ("success", "pipeline_from_config")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_FROM_CONFIG_FIELD_NUMBER: _ClassVar[int]
    success: bool
    pipeline_from_config: bool
    def __init__(self, success: bool = ..., pipeline_from_config: bool = ...) -> None: ...

class TrainRequest(_message.Message):
    __slots__ = ("session_id", "trainer_type", "data", "training")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    TRAINER_TYPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    TRAINING_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    trainer_type: TrainerType
    data: DataConfig
    training: TrainingConfig
    def __init__(self, session_id: _Optional[str] = ..., trainer_type: _Optional[_Union[TrainerType, str]] = ..., data: _Optional[_Union[DataConfig, _Mapping]] = ..., training: _Optional[_Union[TrainingConfig, _Mapping]] = ...) -> None: ...

class GetTrainStatusRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class GetTrainStatusResponse(_message.Message):
    __slots__ = ("latest_progress",)
    LATEST_PROGRESS_FIELD_NUMBER: _ClassVar[int]
    latest_progress: TrainResponse
    def __init__(self, latest_progress: _Optional[_Union[TrainResponse, _Mapping]] = ...) -> None: ...

class StopTrainRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class StopTrainResponse(_message.Message):
    __slots__ = ("accepted", "message")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    message: str
    def __init__(self, accepted: bool = ..., message: _Optional[str] = ...) -> None: ...

class GetTrainingCapabilitiesRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetTrainingCapabilitiesResponse(_message.Message):
    __slots__ = ("supported_optimizers", "supported_schedulers", "supported_callbacks", "optimizer_params", "scheduler_params")
    SUPPORTED_OPTIMIZERS_FIELD_NUMBER: _ClassVar[int]
    SUPPORTED_SCHEDULERS_FIELD_NUMBER: _ClassVar[int]
    SUPPORTED_CALLBACKS_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZER_PARAMS_FIELD_NUMBER: _ClassVar[int]
    SCHEDULER_PARAMS_FIELD_NUMBER: _ClassVar[int]
    supported_optimizers: _containers.RepeatedScalarFieldContainer[str]
    supported_schedulers: _containers.RepeatedScalarFieldContainer[str]
    supported_callbacks: _containers.RepeatedCompositeFieldContainer[CallbackTypeInfo]
    optimizer_params: OptimizerParamsSchema
    scheduler_params: SchedulerParamsSchema
    def __init__(self, supported_optimizers: _Optional[_Iterable[str]] = ..., supported_schedulers: _Optional[_Iterable[str]] = ..., supported_callbacks: _Optional[_Iterable[_Union[CallbackTypeInfo, _Mapping]]] = ..., optimizer_params: _Optional[_Union[OptimizerParamsSchema, _Mapping]] = ..., scheduler_params: _Optional[_Union[SchedulerParamsSchema, _Mapping]] = ...) -> None: ...

class SavePipelineRequest(_message.Message):
    __slots__ = ("session_id", "pipeline_path", "metadata")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_PATH_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    pipeline_path: str
    metadata: PipelineMetadata
    def __init__(self, session_id: _Optional[str] = ..., pipeline_path: _Optional[str] = ..., metadata: _Optional[_Union[PipelineMetadata, _Mapping]] = ...) -> None: ...

class SavePipelineResponse(_message.Message):
    __slots__ = ("success", "pipeline_path", "weights_path")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_PATH_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    success: bool
    pipeline_path: str
    weights_path: str
    def __init__(self, success: bool = ..., pipeline_path: _Optional[str] = ..., weights_path: _Optional[str] = ...) -> None: ...

class LoadPipelineRequest(_message.Message):
    __slots__ = ("session_id", "pipeline", "data_module")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_FIELD_NUMBER: _ClassVar[int]
    DATA_MODULE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    pipeline: PipelineConfig
    data_module: str
    def __init__(self, session_id: _Optional[str] = ..., pipeline: _Optional[_Union[PipelineConfig, _Mapping]] = ..., data_module: _Optional[str] = ...) -> None: ...

class LoadPipelineResponse(_message.Message):
    __slots__ = ("success", "metadata")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    success: bool
    metadata: PipelineMetadata
    def __init__(self, success: bool = ..., metadata: _Optional[_Union[PipelineMetadata, _Mapping]] = ...) -> None: ...

class SaveTrainRunRequest(_message.Message):
    __slots__ = ("session_id", "trainrun_path", "save_weights")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    TRAINRUN_PATH_FIELD_NUMBER: _ClassVar[int]
    SAVE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    trainrun_path: str
    save_weights: bool
    def __init__(self, session_id: _Optional[str] = ..., trainrun_path: _Optional[str] = ..., save_weights: bool = ...) -> None: ...

class SaveTrainRunResponse(_message.Message):
    __slots__ = ("success", "trainrun_path", "pipeline_path", "weights_path")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    TRAINRUN_PATH_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_PATH_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    success: bool
    trainrun_path: str
    pipeline_path: str
    weights_path: str
    def __init__(self, success: bool = ..., trainrun_path: _Optional[str] = ..., pipeline_path: _Optional[str] = ..., weights_path: _Optional[str] = ...) -> None: ...

class RestoreTrainRunRequest(_message.Message):
    __slots__ = ("trainrun_path", "weights_path", "strict", "session_id")
    TRAINRUN_PATH_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    STRICT_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    trainrun_path: str
    weights_path: str
    strict: bool
    session_id: str
    def __init__(self, trainrun_path: _Optional[str] = ..., weights_path: _Optional[str] = ..., strict: bool = ..., session_id: _Optional[str] = ...) -> None: ...

class RestoreTrainRunResponse(_message.Message):
    __slots__ = ("session_id", "trainrun")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    TRAINRUN_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    trainrun: TrainRunConfig
    def __init__(self, session_id: _Optional[str] = ..., trainrun: _Optional[_Union[TrainRunConfig, _Mapping]] = ...) -> None: ...

class GetPipelineInputsRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class GetPipelineInputsResponse(_message.Message):
    __slots__ = ("input_names", "input_specs")
    class InputSpecsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: TensorSpec
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TensorSpec, _Mapping]] = ...) -> None: ...
    INPUT_NAMES_FIELD_NUMBER: _ClassVar[int]
    INPUT_SPECS_FIELD_NUMBER: _ClassVar[int]
    input_names: _containers.RepeatedScalarFieldContainer[str]
    input_specs: _containers.MessageMap[str, TensorSpec]
    def __init__(self, input_names: _Optional[_Iterable[str]] = ..., input_specs: _Optional[_Mapping[str, TensorSpec]] = ...) -> None: ...

class GetPipelineOutputsRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class GetPipelineOutputsResponse(_message.Message):
    __slots__ = ("output_names", "output_specs")
    class OutputSpecsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: TensorSpec
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TensorSpec, _Mapping]] = ...) -> None: ...
    OUTPUT_NAMES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SPECS_FIELD_NUMBER: _ClassVar[int]
    output_names: _containers.RepeatedScalarFieldContainer[str]
    output_specs: _containers.MessageMap[str, TensorSpec]
    def __init__(self, output_names: _Optional[_Iterable[str]] = ..., output_specs: _Optional[_Mapping[str, TensorSpec]] = ...) -> None: ...

class GetPipelineVisualizationRequest(_message.Message):
    __slots__ = ("session_id", "format", "config_content")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    CONFIG_CONTENT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    format: str
    config_content: str
    def __init__(self, session_id: _Optional[str] = ..., format: _Optional[str] = ..., config_content: _Optional[str] = ...) -> None: ...

class GetPipelineVisualizationResponse(_message.Message):
    __slots__ = ("image_data", "format")
    IMAGE_DATA_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    image_data: bytes
    format: str
    def __init__(self, image_data: _Optional[bytes] = ..., format: _Optional[str] = ...) -> None: ...

class InferenceRequest(_message.Message):
    __slots__ = ("session_id", "inputs", "output_specs")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    INPUTS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SPECS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    inputs: InputBatch
    output_specs: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, session_id: _Optional[str] = ..., inputs: _Optional[_Union[InputBatch, _Mapping]] = ..., output_specs: _Optional[_Iterable[str]] = ...) -> None: ...

class InferenceResponse(_message.Message):
    __slots__ = ("outputs", "metrics")
    class OutputsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: Tensor
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...
    class MetricsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    outputs: _containers.MessageMap[str, Tensor]
    metrics: _containers.ScalarMap[str, float]
    def __init__(self, outputs: _Optional[_Mapping[str, Tensor]] = ..., metrics: _Optional[_Mapping[str, float]] = ...) -> None: ...

class PluginManifest(_message.Message):
    __slots__ = ("config_bytes",)
    CONFIG_BYTES_FIELD_NUMBER: _ClassVar[int]
    config_bytes: bytes
    def __init__(self, config_bytes: _Optional[bytes] = ...) -> None: ...

class PluginInfo(_message.Message):
    __slots__ = ("name", "type", "source", "tag", "capabilities")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    TAG_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    name: str
    type: str
    source: str
    tag: str
    capabilities: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, name: _Optional[str] = ..., type: _Optional[str] = ..., source: _Optional[str] = ..., tag: _Optional[str] = ..., capabilities: _Optional[_Iterable[str]] = ...) -> None: ...

class PortSpec(_message.Message):
    __slots__ = ("name", "dtype", "shape", "optional", "description", "variadic")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    OPTIONAL_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    VARIADIC_FIELD_NUMBER: _ClassVar[int]
    name: str
    dtype: DType
    shape: _containers.RepeatedScalarFieldContainer[int]
    optional: bool
    description: str
    variadic: bool
    def __init__(self, name: _Optional[str] = ..., dtype: _Optional[_Union[DType, str]] = ..., shape: _Optional[_Iterable[int]] = ..., optional: bool = ..., description: _Optional[str] = ..., variadic: bool = ...) -> None: ...

class NodeInfo(_message.Message):
    __slots__ = ("class_name", "full_path", "source", "plugin_name", "input_specs", "output_specs", "icon_svg", "category", "tags", "doc_summary", "hparams", "availability", "hparams_declared")
    class InputSpecsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: PortSpec
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[PortSpec, _Mapping]] = ...) -> None: ...
    class OutputSpecsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: PortSpec
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[PortSpec, _Mapping]] = ...) -> None: ...
    CLASS_NAME_FIELD_NUMBER: _ClassVar[int]
    FULL_PATH_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    PLUGIN_NAME_FIELD_NUMBER: _ClassVar[int]
    INPUT_SPECS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SPECS_FIELD_NUMBER: _ClassVar[int]
    ICON_SVG_FIELD_NUMBER: _ClassVar[int]
    CATEGORY_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    DOC_SUMMARY_FIELD_NUMBER: _ClassVar[int]
    HPARAMS_FIELD_NUMBER: _ClassVar[int]
    AVAILABILITY_FIELD_NUMBER: _ClassVar[int]
    HPARAMS_DECLARED_FIELD_NUMBER: _ClassVar[int]
    class_name: str
    full_path: str
    source: str
    plugin_name: str
    input_specs: _containers.MessageMap[str, PortSpec]
    output_specs: _containers.MessageMap[str, PortSpec]
    icon_svg: bytes
    category: NodeCategory
    tags: _containers.RepeatedScalarFieldContainer[NodeTag]
    doc_summary: str
    hparams: _containers.RepeatedCompositeFieldContainer[HparamSpec]
    availability: NodeAvailability
    hparams_declared: bool
    def __init__(self, class_name: _Optional[str] = ..., full_path: _Optional[str] = ..., source: _Optional[str] = ..., plugin_name: _Optional[str] = ..., input_specs: _Optional[_Mapping[str, PortSpec]] = ..., output_specs: _Optional[_Mapping[str, PortSpec]] = ..., icon_svg: _Optional[bytes] = ..., category: _Optional[_Union[NodeCategory, str]] = ..., tags: _Optional[_Iterable[_Union[NodeTag, str]]] = ..., doc_summary: _Optional[str] = ..., hparams: _Optional[_Iterable[_Union[HparamSpec, _Mapping]]] = ..., availability: _Optional[_Union[NodeAvailability, str]] = ..., hparams_declared: bool = ...) -> None: ...

class HparamSpec(_message.Message):
    __slots__ = ("name", "type", "list", "default_json", "required", "nullable", "min", "max", "choices_json", "description")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    LIST_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_JSON_FIELD_NUMBER: _ClassVar[int]
    REQUIRED_FIELD_NUMBER: _ClassVar[int]
    NULLABLE_FIELD_NUMBER: _ClassVar[int]
    MIN_FIELD_NUMBER: _ClassVar[int]
    MAX_FIELD_NUMBER: _ClassVar[int]
    CHOICES_JSON_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    name: str
    type: str
    list: bool
    default_json: str
    required: bool
    nullable: bool
    min: float
    max: float
    choices_json: _containers.RepeatedScalarFieldContainer[str]
    description: str
    def __init__(self, name: _Optional[str] = ..., type: _Optional[str] = ..., list: bool = ..., default_json: _Optional[str] = ..., required: bool = ..., nullable: bool = ..., min: _Optional[float] = ..., max: _Optional[float] = ..., choices_json: _Optional[_Iterable[str]] = ..., description: _Optional[str] = ...) -> None: ...

class LoadPluginRequest(_message.Message):
    __slots__ = ("session_id", "manifest")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    MANIFEST_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    manifest: PluginManifest
    def __init__(self, session_id: _Optional[str] = ..., manifest: _Optional[_Union[PluginManifest, _Mapping]] = ...) -> None: ...

class LoadPluginResponse(_message.Message):
    __slots__ = ("registered_plugin", "error")
    REGISTERED_PLUGIN_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    registered_plugin: str
    error: str
    def __init__(self, registered_plugin: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class ListLoadedPluginsRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class ListLoadedPluginsResponse(_message.Message):
    __slots__ = ("plugins",)
    PLUGINS_FIELD_NUMBER: _ClassVar[int]
    plugins: _containers.RepeatedCompositeFieldContainer[PluginInfo]
    def __init__(self, plugins: _Optional[_Iterable[_Union[PluginInfo, _Mapping]]] = ...) -> None: ...

class GetPluginInfoRequest(_message.Message):
    __slots__ = ("session_id", "plugin_name")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PLUGIN_NAME_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    plugin_name: str
    def __init__(self, session_id: _Optional[str] = ..., plugin_name: _Optional[str] = ...) -> None: ...

class GetPluginInfoResponse(_message.Message):
    __slots__ = ("plugin",)
    PLUGIN_FIELD_NUMBER: _ClassVar[int]
    plugin: PluginInfo
    def __init__(self, plugin: _Optional[_Union[PluginInfo, _Mapping]] = ...) -> None: ...

class ListAvailableNodesRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class ListAvailableNodesResponse(_message.Message):
    __slots__ = ("nodes",)
    NODES_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[NodeInfo]
    def __init__(self, nodes: _Optional[_Iterable[_Union[NodeInfo, _Mapping]]] = ...) -> None: ...

class ClearPluginCacheRequest(_message.Message):
    __slots__ = ("plugin_name",)
    PLUGIN_NAME_FIELD_NUMBER: _ClassVar[int]
    plugin_name: str
    def __init__(self, plugin_name: _Optional[str] = ...) -> None: ...

class ClearPluginCacheResponse(_message.Message):
    __slots__ = ("cleared_count",)
    CLEARED_COUNT_FIELD_NUMBER: _ClassVar[int]
    cleared_count: int
    def __init__(self, cleared_count: _Optional[int] = ...) -> None: ...

class SetProfilingRequest(_message.Message):
    __slots__ = ("session_id", "enabled", "synchronize_cuda", "reset", "skip_first_n")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    SYNCHRONIZE_CUDA_FIELD_NUMBER: _ClassVar[int]
    RESET_FIELD_NUMBER: _ClassVar[int]
    SKIP_FIRST_N_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    enabled: bool
    synchronize_cuda: bool
    reset: bool
    skip_first_n: int
    def __init__(self, session_id: _Optional[str] = ..., enabled: bool = ..., synchronize_cuda: bool = ..., reset: bool = ..., skip_first_n: _Optional[int] = ...) -> None: ...

class SetProfilingResponse(_message.Message):
    __slots__ = ("profiling_enabled",)
    PROFILING_ENABLED_FIELD_NUMBER: _ClassVar[int]
    profiling_enabled: bool
    def __init__(self, profiling_enabled: bool = ...) -> None: ...

class GetProfilingSummaryRequest(_message.Message):
    __slots__ = ("session_id", "stage")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    stage: ExecutionStage
    def __init__(self, session_id: _Optional[str] = ..., stage: _Optional[_Union[ExecutionStage, str]] = ...) -> None: ...

class GetProfilingSummaryResponse(_message.Message):
    __slots__ = ("node_stats",)
    NODE_STATS_FIELD_NUMBER: _ClassVar[int]
    node_stats: _containers.RepeatedCompositeFieldContainer[NodeProfilingStats]
    def __init__(self, node_stats: _Optional[_Iterable[_Union[NodeProfilingStats, _Mapping]]] = ...) -> None: ...

class NodeProfilingStats(_message.Message):
    __slots__ = ("node_name", "stage", "count", "mean_ms", "median_ms", "std_ms", "min_ms", "max_ms", "total_ms", "last_ms", "flops_per_call")
    NODE_NAME_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    COUNT_FIELD_NUMBER: _ClassVar[int]
    MEAN_MS_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_MS_FIELD_NUMBER: _ClassVar[int]
    STD_MS_FIELD_NUMBER: _ClassVar[int]
    MIN_MS_FIELD_NUMBER: _ClassVar[int]
    MAX_MS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    LAST_MS_FIELD_NUMBER: _ClassVar[int]
    FLOPS_PER_CALL_FIELD_NUMBER: _ClassVar[int]
    node_name: str
    stage: ExecutionStage
    count: int
    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    total_ms: float
    last_ms: float
    flops_per_call: int
    def __init__(self, node_name: _Optional[str] = ..., stage: _Optional[_Union[ExecutionStage, str]] = ..., count: _Optional[int] = ..., mean_ms: _Optional[float] = ..., median_ms: _Optional[float] = ..., std_ms: _Optional[float] = ..., min_ms: _Optional[float] = ..., max_ms: _Optional[float] = ..., total_ms: _Optional[float] = ..., last_ms: _Optional[float] = ..., flops_per_call: _Optional[int] = ...) -> None: ...

class InitializeSessionRequest(_message.Message):
    __slots__ = ("session_id", "search_paths", "resolved_plugins_json", "output_dir", "scratch_dir")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SEARCH_PATHS_FIELD_NUMBER: _ClassVar[int]
    RESOLVED_PLUGINS_JSON_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    SCRATCH_DIR_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    search_paths: _containers.RepeatedScalarFieldContainer[str]
    resolved_plugins_json: bytes
    output_dir: str
    scratch_dir: str
    def __init__(self, session_id: _Optional[str] = ..., search_paths: _Optional[_Iterable[str]] = ..., resolved_plugins_json: _Optional[bytes] = ..., output_dir: _Optional[str] = ..., scratch_dir: _Optional[str] = ...) -> None: ...

class InitializeSessionResponse(_message.Message):
    __slots__ = ("ok",)
    OK_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    def __init__(self, ok: bool = ...) -> None: ...

class StopRunRequest(_message.Message):
    __slots__ = ("session_id", "grace_seconds")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    GRACE_SECONDS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    grace_seconds: int
    def __init__(self, session_id: _Optional[str] = ..., grace_seconds: _Optional[int] = ...) -> None: ...

class StopRunResponse(_message.Message):
    __slots__ = ("ok",)
    OK_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    def __init__(self, ok: bool = ...) -> None: ...

class HealthCheckRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthCheckResponse(_message.Message):
    __slots__ = ("status",)
    class ServingStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        SERVING_STATUS_UNSPECIFIED: _ClassVar[HealthCheckResponse.ServingStatus]
        SERVING_STATUS_SERVING: _ClassVar[HealthCheckResponse.ServingStatus]
        SERVING_STATUS_NOT_SERVING: _ClassVar[HealthCheckResponse.ServingStatus]
    SERVING_STATUS_UNSPECIFIED: HealthCheckResponse.ServingStatus
    SERVING_STATUS_SERVING: HealthCheckResponse.ServingStatus
    SERVING_STATUS_NOT_SERVING: HealthCheckResponse.ServingStatus
    STATUS_FIELD_NUMBER: _ClassVar[int]
    status: HealthCheckResponse.ServingStatus
    def __init__(self, status: _Optional[_Union[HealthCheckResponse.ServingStatus, str]] = ...) -> None: ...
