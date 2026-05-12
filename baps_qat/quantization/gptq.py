"""GPTQ-style PTQ initialization shim.

This prototype does not reimplement GPTQ's Hessian solver. It provides a
registered quantizer that uses the same uniform fake-quant interface after
post-training initialization, so YAML sweeps can include a GPTQ baseline.
"""

from __future__ import annotations

from typing import Any

from baps_qat.core.registry import QUANTIZER_REGISTRY
from baps_qat.quantization.uniform import UniformQuantizer


@QUANTIZER_REGISTRY.register("gptq")
class GPTQQuantizer(UniformQuantizer):
    """Uniform quantizer with a GPTQ-compatible config surface."""

    def __init__(
        self,
        bits: int,
        group_size: int = 128,
        symmetric: bool = True,
        damping: float = 0.01,
        **kw: Any,
    ):
        """Initialize a GPTQ-style quantizer shim."""
        super().__init__(bits=bits, group_size=group_size, symmetric=symmetric, **kw)
        self.damping = float(damping)

