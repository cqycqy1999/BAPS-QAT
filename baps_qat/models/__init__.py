"""Model adapters and block extraction helpers."""

from baps_qat.models.adapter import HFBlockAdapter
from baps_qat.models.block_extractor import (
    extract_blocks,
    freeze_except_blocks,
    iter_block_windows,
    replace_blocks,
)
from baps_qat.models.llama_adapter import LlamaAdapter
from baps_qat.models.qwen_adapter import Qwen2Adapter

__all__ = [
    "HFBlockAdapter",
    "LlamaAdapter",
    "Qwen2Adapter",
    "extract_blocks",
    "freeze_except_blocks",
    "iter_block_windows",
    "replace_blocks",
]

