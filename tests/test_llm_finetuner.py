import ast
import json

from libkt.config import LLMConfig
from libkt.llm.finetuner import LLMSFTFinetuner, _SFT_WORKER_SCRIPT


def test_llm_sft_worker_uses_prompt_completion_loss():
    ast.parse(_SFT_WORKER_SCRIPT)
    assert '"completion_only_loss": True' in _SFT_WORKER_SCRIPT
    assert "assistant_only_loss" not in _SFT_WORKER_SCRIPT
    assert "class NonShufflingSFTTrainer(SFTTrainer)" in _SFT_WORKER_SCRIPT
    assert "def _get_train_sampler(self, train_dataset=None)" in _SFT_WORKER_SCRIPT
    assert "trainer = NonShufflingSFTTrainer(" in _SFT_WORKER_SCRIPT


def test_llm_sft_finetuner_writes_dataset_and_uses_vllm_gpu_env(
    tmp_path,
    monkeypatch,
):
    config = LLMConfig(
        model_name="org/base-model",
        vllm_gpu_ids=[2, 3],
        finetune_mixed_precision="bf16",
    )
    finetuner = LLMSFTFinetuner(config, output_dir=tmp_path)
    dataset_path = finetuner.write_dataset(
        [
            {
                "prompt": [
                    {"role": "user", "content": "Question"},
                ],
                "completion": [
                    {"role": "assistant", "content": "Answer"},
                ],
                "epoch": 1,
            },
            {
                "prompt": [
                    {"content": "Question", "role": "user"},
                ],
                "completion": [
                    {"content": "Answer", "role": "assistant"},
                ],
                "epoch": 2,
            },
            {
                "prompt": [
                    {"role": "user", "content": "Question"},
                ],
                "completion": [
                    {"role": "assistant", "content": "Different answer"},
                ],
                "epoch": 3,
            },
        ],
        epoch=1,
    )

    captured = {}

    def fake_run(command, cwd, env, check):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["env"] = env
        captured["check"] = check

    monkeypatch.setattr("libkt.llm.finetuner.subprocess.run", fake_run)

    result = finetuner.finetune_epoch(epoch=1, dataset_path=dataset_path)

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3
    assert [row["epoch"] for row in rows] == [1, 2, 3]
    assert all(set(row) == {"prompt", "completion", "epoch"} for row in rows)
    assert result.adapter_path == tmp_path / "llm_finetune" / "epoch_0001"
    assert result.model_name == "libkt_lora_epoch_0001"
    assert captured["check"] is True
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert "accelerate.commands.launch" in captured["command"]
    assert "--num_processes" in captured["command"]
    assert "2" in captured["command"]
    assert "--mixed_precision" in captured["command"]
    assert "bf16" in captured["command"]

    run_config = json.loads(result.run_config_path.read_text(encoding="utf-8"))
    assert run_config["dataset_path"] == str(dataset_path.resolve())
    assert run_config["base_model_name"] == "org/base-model"
