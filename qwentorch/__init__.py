"""Educational pure-PyTorch Qwen4-35B-A3B model, training, and inference package."""

from qwentorch.artifacts import (
    LoadedSnapshot,
    RunPaths,
    StepMetrics,
    WorkspacePaths,
    format_run_id,
    load_run_snapshot,
    sanitize_slug,
    save_run_snapshot,
)
from qwentorch.config import GenerationConfig, Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig, TrainConfig, resolve_device
from qwentorch.model import Qwen4DecoderLayer, Qwen4ForCausalLM, Qwen4HybridCache, Qwen4ModelOutput
from qwentorch.tokenizer import Qwen4Tokenizer
from qwentorch.vision import Qwen4VisionTransformer

__version__ = "0.1.0"

__all__ = [
    "GenerationConfig",
    "LoadedSnapshot",
    "Qwen4Config",
    "Qwen4DecoderLayer",
    "Qwen4ForCausalLM",
    "Qwen4HybridCache",
    "Qwen4ModelOutput",
    "Qwen4TextConfig",
    "Qwen4Tokenizer",
    "Qwen4VisionConfig",
    "Qwen4VisionTransformer",
    "RunPaths",
    "StepMetrics",
    "TrainConfig",
    "WorkspacePaths",
    "__version__",
    "format_run_id",
    "load_run_snapshot",
    "resolve_device",
    "sanitize_slug",
    "save_run_snapshot",
]
