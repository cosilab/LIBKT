"""SFT LoRA finetuning utilities for likelihood LLMs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..config import LLMConfig

logger = logging.getLogger(__name__)


_SFT_WORKER_SCRIPT = r"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from torch.utils.data import SequentialSampler
from torch.utils.data.distributed import DistributedSampler

def _torch_dtype(name: str):
    value = str(name or "auto").lower()
    if value == "auto":
        return "auto"
    if value in {"float16", "fp16", "half"}:
        return torch.float16
    if value in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if value in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported finetune_torch_dtype={name!r}.")


def _supported_kwargs(callable_obj, kwargs: dict):
    signature = inspect.signature(callable_obj)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in signature.parameters}

class NonShufflingSFTTrainer(SFTTrainer):
    def _get_train_sampler(self, train_dataset=None):
        train_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if train_dataset is None or not hasattr(train_dataset, "__len__"):
            return None
            
        # Single GPU / CPU setup
        if self.args.world_size <= 1:
            return SequentialSampler(train_dataset)
        
        # Multi-GPU / Distributed setup
        else:
            return DistributedSampler(
                train_dataset,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                shuffle=False,
            )

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-config", required=True)
    args = parser.parse_args()

    with open(args.run_config, encoding="utf-8") as f:
        config = json.load(f)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "json",
        data_files={"train": config["dataset_path"]},
    )["train"]

    tokenizer = AutoTokenizer.from_pretrained(config["base_model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"torch_dtype": _torch_dtype(config["torch_dtype"])}
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model_name"],
        **model_kwargs,
    )

    previous_adapter_path = config.get("previous_adapter_path")
    peft_config = None
    if previous_adapter_path:
        model = PeftModel.from_pretrained(
            model,
            previous_adapter_path,
            is_trainable=True,
        )
    else:
        lora_kwargs = {
            "r": int(config["lora_r"]),
            "lora_alpha": int(config["lora_alpha"]),
            "lora_dropout": float(config["lora_dropout"]),
            "bias": str(config["lora_bias"]),
            "task_type": "CAUSAL_LM",
        }
        target_modules = config.get("lora_target_modules")
        if target_modules:
            lora_kwargs["target_modules"] = list(target_modules)
        peft_config = LoraConfig(**lora_kwargs)

    sft_kwargs = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "num_train_epochs": float(config["num_train_epochs"]),
        "learning_rate": float(config["learning_rate"]),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "save_strategy": "no",
        "report_to": [],
        "remove_unused_columns": True,
        "packing": False,
        "use_liger_kernel": True,
        "completion_only_loss": True,
    }
    sft_signature = inspect.signature(SFTConfig)
    if "max_length" in sft_signature.parameters:
        sft_kwargs["max_length"] = int(config["max_seq_length"])
    elif "max_seq_length" in sft_signature.parameters:
        sft_kwargs["max_seq_length"] = int(config["max_seq_length"])

    sft_config = SFTConfig(**_supported_kwargs(SFTConfig, sft_kwargs))

    trainer_kwargs = {
        "model": model,
        "args": sft_config,
        "train_dataset": dataset,
    }
    trainer_signature = inspect.signature(SFTTrainer)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = NonShufflingSFTTrainer(**_supported_kwargs(NonShufflingSFTTrainer, trainer_kwargs))
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class FinetuneResult:
    """Result of one SFT finetuning epoch."""

    adapter_path: Path
    model_name: str
    dataset_path: Path
    run_config_path: Path


class LLMSFTFinetuner:
    """Run TRL SFT LoRA finetuning through Accelerate."""

    def __init__(
        self,
        config: LLMConfig,
        output_dir: str | Path,
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.root_dir = self.output_dir / config.finetune_output_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def adapter_dir(self, epoch: int) -> Path:
        """Return the output adapter directory for an EM epoch."""
        return self.root_dir / f"epoch_{int(epoch):04d}"

    def adapter_model_name(self, epoch: int) -> str:
        """Return the vLLM request alias for an epoch adapter."""
        return f"libkt_lora_epoch_{int(epoch):04d}"

    def dataset_dir(self, epoch: int) -> Path:
        """Return the generated dataset directory for an EM epoch."""
        return self.root_dir / "datasets" / f"epoch_{int(epoch):04d}"

    def write_dataset(
        self,
        records: Iterable[Mapping[str, Any]],
        epoch: int,
    ) -> Path:
        """Write prompt/completion JSONL records and return the path."""
        dataset_dir = self.dataset_dir(epoch)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = dataset_dir / "train.jsonl"

        count = 0
        with open(dataset_path, "w", encoding="utf-8") as f:
            for record in records:
                row = dict(record)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1

        if count == 0:
            raise ValueError("Cannot finetune LLM: generated SFT dataset is empty.")

        logger.info("Wrote %d SFT examples to %s.", count, dataset_path)
        return dataset_path

    def finetune_epoch(
        self,
        *,
        epoch: int,
        dataset_path: str | Path,
        previous_adapter_path: str | Path | None = None,
    ) -> FinetuneResult:
        """Run SFT for one EM epoch and return the saved adapter path."""
        adapter_path = self.adapter_dir(epoch)
        adapter_path.mkdir(parents=True, exist_ok=True)
        run_config_path = adapter_path / "sft_run_config.json"
        worker_path = self.root_dir / "_sft_worker.py"
        worker_path.write_text(_SFT_WORKER_SCRIPT, encoding="utf-8")

        run_config = {
            "base_model_name": self.config.model_name,
            "dataset_path": str(Path(dataset_path).resolve()),
            "output_dir": str(adapter_path.resolve()),
            "previous_adapter_path": (
                str(Path(previous_adapter_path).resolve())
                if previous_adapter_path
                else None
            ),
            "num_train_epochs": self.config.finetune_num_train_epochs,
            "learning_rate": self.config.finetune_learning_rate,
            "per_device_train_batch_size": self.config.finetune_batch_size,
            "gradient_accumulation_steps": (
                self.config.finetune_gradient_accumulation_steps
            ),
            "max_seq_length": self.config.finetune_max_seq_length,
            "torch_dtype": self.config.finetune_torch_dtype,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "lora_target_modules": self.config.lora_target_modules,
            "lora_bias": self.config.lora_bias,
        }
        with open(run_config_path, "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)

        gpu_ids = self.config.vllm_gpu_ids or []
        env = os.environ.copy()
        if gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in gpu_ids)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")

        num_processes = max(1, len(gpu_ids))
        command = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
            "--num_processes",
            str(num_processes),
            "--mixed_precision",
            str(self.config.finetune_mixed_precision),
            str(worker_path.resolve()),
            "--run-config",
            str(run_config_path.resolve()),
        ]

        logger.info(
            "Starting LLM SFT finetuning for EM epoch %d on GPUs=%s.",
            epoch,
            gpu_ids or "default",
        )
        subprocess.run(
            command,
            cwd=str(self.output_dir),
            env=env,
            check=True,
        )

        return FinetuneResult(
            adapter_path=adapter_path,
            model_name=self.adapter_model_name(epoch),
            dataset_path=Path(dataset_path),
            run_config_path=run_config_path,
        )
