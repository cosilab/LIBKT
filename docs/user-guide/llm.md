# LLM backends

LLM tasks have separate configuration sections so that construction,
likelihood scoring, generation, and grading can use different models.

## Task settings

| Section | Used for |
| --- | --- |
| `construction_llm` | Q-matrix and skill graph construction |
| `likelihood_llm` | Answer likelihoods, or direct LLMKT inference |
| `generation_llm` | Simulating student answers |
| `grading_llm` | Training and validation semantic grades |
| `test_grading_llm` | Semantic grading of generated answers |

Use `likelihood_llm.mode="nonllm"` to disable answer likelihood scoring.
This does not disable separately configured construction or grading tasks.

## A running vLLM server

Set `backend="vllm"`, `model_name`, and `llm_base_url` for the relevant task:

```json
{
  "generation_llm": {
    "backend": "vllm",
    "model_name": "your-model-name",
    "llm_base_url": "http://localhost:8000",
    "temperature": 0.0,
    "max_tokens": 4096
  }
}
```

The base installation includes the HTTP client and tokenizer support. If
LIBKT loads the model locally, install the `llm` extra in a compatible Linux
environment and leave `llm_base_url` empty. GPU allocation and memory
utilization are configurable through the LLM and training settings.

## Hosted APIs

The OpenAI and Anthropic clients use the credentials selected by each task's
config. Common settings include `backend`, `model_name`, `temperature`,
`max_tokens`, and `batch_size`. Select the credential variable through
`openai_api_key_env` or `anthropic_api_key_env`.

```json
{
  "test_grading_llm": {
    "backend": "openai",
    "model_name": "your-model-name",
    "openai_api_key_env": "OPENAI_API_KEY",
    "max_tokens": 512
  }
}
```

Set the named environment variable before running the experiment. API keys
belong in the environment, outside the config files.

## Cached likelihoods and resuming generation

`libkt --offline` uses existing answer-likelihood caches. The tokenizer must
also be available locally, and each requested score must already be cached.
This option concerns likelihood scoring; configure other LLM tasks separately.

Generated-code evaluation saves a per-batch response cache. An interrupted
invocation resumes from that cache. A saved `generated_codes.json` can be
reevaluated without generating the answers again.

## Usage accounting

Runs record token usage when the backend supplies it. Input, output, cached
input, and reasoning-token counts are retained separately where available.
Unknown provider counts remain `null`; aggregate fields for known usage help
distinguish complete totals from partially observed ones.

See [running experiments](../experiments.md) for generated-code evaluation
and the [configuration API](../reference/configuration.md) for backend fields.
