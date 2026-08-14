"""Machine Learning surrogate module for reservoir simulation."""

from reservoirsim_ai.ml.dataset import (
    generate_training_data,
    split_dataset,
    save_dataset,
    load_dataset,
)
from reservoirsim_ai.ml.surrogate import (
    SurrogateBuilder,
    SurrogateResult,
    compare_surrogates,
)

__all__ = [
    "generate_training_data",
    "split_dataset",
    "save_dataset",
    "load_dataset",
    "SurrogateBuilder",
    "SurrogateResult",
    "compare_surrogates",
]