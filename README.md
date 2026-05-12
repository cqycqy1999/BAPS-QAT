# BAPS-QAT

Bit-Aware Predictive Selection for Multi-Block QAT is a research prototype that
combines PreSelect-style data selection with block-local and multi-block
quantization-aware training.

The implementation is intentionally modular:

- Replaceable components inherit from `baps_qat.core.base`.
- Components are created from YAML via global registries in
  `baps_qat.core.registry`.
- Long-running entry points are Hydra-driven and write to
  `outputs/{exp_name}/{timestamp}/`.
- Tests use toy models and corpora so the pipeline can be checked without
  downloading large models.

## Quick Start

```bash
python3 -m pip install -e ".[dev]"
make test
```

Example Hydra entry point:

```bash
python3 -m baps_qat.cli.run_qat trainer=multi_block selector=baps
```

The large-model defaults are configuration placeholders for Llama/Qwen-style
causal LMs. Use the tiny tests as the executable contract for the prototype
before scaling to real checkpoints.
