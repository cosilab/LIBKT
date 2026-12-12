# Configuration API

Create an `ExperimentConfig` directly, or call `from_dict` / `from_json`
to load nested settings. `to_dict` and `to_json` serialize the result.

## Experiment configuration

```{eval-rst}
.. autoclass:: libkt.config.ExperimentConfig
   :members: from_dict, from_json, to_dict, to_json
```

## Configuration sections

```{eval-rst}
.. automodule:: libkt.config
   :members: DataConfig, EmissionConfig, TransitionConfig, DBNConfig, LLMConfig, GradingLLMConfig, QMatrixConfig, SkillGraphConfig, TrainingConfig, validate_observation_epsilon
   :member-order: bysource
```
