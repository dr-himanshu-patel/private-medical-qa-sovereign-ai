"""Int8 weight quantization, the way local serving actually uses it.

Each weight row is scaled to [-127, 127] integers with a per-row scale
factor. Storage drops from 4 bytes/weight (fp32) to 1 byte/weight,
plus a handful of scale factors. The evaluation measures what that
compression costs in accuracy — usually very little, which is why
quantized local models are practical.
"""
from __future__ import annotations

import copy

from .model import LogisticRegression


def quantize_int8(model: LogisticRegression) -> LogisticRegression:
    """Return a copy whose weights passed through int8 round-trip."""
    quantized = copy.deepcopy(model)
    for k, row in enumerate(model.weights):
        scale = max(abs(w) for w in row) / 127.0 or 1.0
        quantized.weights[k] = [
            round(max(-127, min(127, w / scale))) * scale for w in row
        ]
    return quantized


def model_size_bytes(model: LogisticRegression, bytes_per_weight: int) -> int:
    return model.n_parameters() * bytes_per_weight
