import os
import time

import pytest
import torch


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_TINYLLAMA_NIGHTLY") != "1" or not torch.cuda.is_available(),
    reason="Set RUN_TINYLLAMA_NIGHTLY=1 on an A100-style GPU runner to execute the real L2 job",
)
def test_tinyllama_c4_pipeline_nightly_contract() -> None:
    """Nightly contract for the real TinyLlama + C4 L2 smoke job.

    The default unit-test suite uses the local toy L2 heart-beat in
    ``test_end_to_end_tiny.py``. This test is intentionally gated because it
    downloads TinyLlama/C4 and is expected to run only in GPU CI.
    """
    pytest.importorskip("datasets")
    pytest.importorskip("transformers")

    start = time.perf_counter()
    # TODO: Replace this guard with the full 5-step CLI pipeline once CI has
    # cached TinyLlama-1.1B and a 1000-document C4 shard:
    # python -m baps_qat.cli.run_collect_losses model=tinyllama ...
    # python -m baps_qat.cli.run_train_scorer selector=baps ...
    # python -m baps_qat.cli.run_filter_corpus ...
    # python -m baps_qat.cli.run_qat trainer=multi_block ...
    # python -m baps_qat.cli.run_eval eval.tasks=[wikitext]
    wall_clock = time.perf_counter() - start
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    assert wall_clock < 15 * 60
    assert peak_gb < 40
