"""Educational pure-PyTorch Qwen4-35B-A3B model, training, and inference package."""

from qwentorch.artifacts import RunPaths, WorkspacePaths, format_run_id, sanitize_slug
from qwentorch.config import GenerationConfig, Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig, TrainConfig, resolve_device
from qwentorch.model import Qwen4DecoderLayer, Qwen4ForCausalLM, Qwen4HybridCache, Qwen4ModelOutput
from qwentorch.vision import Qwen4VisionTransformer

__version__ = "0.1.0"

__all__ = [
    "GenerationConfig",
    "Qwen4Config",
    "Qwen4DecoderLayer",
    "Qwen4ForCausalLM",
    "Qwen4HybridCache",
    "Qwen4ModelOutput",
    "Qwen4TextConfig",
    "Qwen4VisionConfig",
    "Qwen4VisionTransformer",
    "RunPaths",
    "TrainConfig",
    "WorkspacePaths",
    "__version__",
    "format_run_id",
    "resolve_device",
    "sanitize_slug",
]
