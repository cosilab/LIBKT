# Test suite

The regression tests were ported from the original LIBKT `src/tests` suite
for the modules shipped by this package. They cover dataset normalization,
models and priors, EM/MLE inference, incremental rubrics, evaluation exports,
LLM client contracts, caching, token accounting, and skill-rubric analysis.

The imported tests use the current API names, callback signatures, prompt
formats, and result schemas. Dataset assets are created in temporary
directories. Standalone research applications are outside this suite's scope.
The original configuration tests live in `test_config_dataclasses.py`;
`test_config.py` also checks the repository's experiment examples. CLI and
installed-package smoke tests remain in `test_cli.py` and `test_package.py`.

Run from the repository root after `python -m pip install -e ".[dev]"`:

```bash
python -m pytest
python -m pytest -q -rs
python -m pytest tests/test_noisy_observation.py tests/test_model.py
```

Tests use synthetic data and mocked model/API clients. They do not require
the original repository, private datasets, model downloads, or live services.
CUDA-specific checks skip on machines without CUDA. The HCGKT integration
check skips when the installed pyKT distribution does not provide that model;
the separate LPKT check still runs.
