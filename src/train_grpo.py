"""
GRPO + (Q)LoRA Training Script for Citation-Hallucination RLVR.

Supports both:
  1. Baseline paper method: `--reward-mode existence` (Goyal, 2026 — Eq. 1)
  2. Proposed novelty method: `--reward-mode relevance` (Relevance-Aware RLVR)

Also supports both LR schedules from Section 3.3:
  - Linear decay from scratch (default)
  - Constant-LR continuation (`--resume-from-checkpoint ... --constant-lr 1.25e-6`)

Hardware presets in `configs/presets.yaml`:
  - `colab_t4_fast` : Colab Free / Kaggle T4 (16GB VRAM, 4-bit QLoRA)
  - `colab_l4_3b`   : Colab Pro L4 (24GB VRAM, LLaMA-3.2-3B-Instruct)
  - `a100_8b_paper` : A100-80GB (LLaMA-3.1-8B-Instruct, exact paper config)
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from typing import Any, Dict, Optional

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from src.data import load_covid_qa_train
from src.relevance import create_relevance_scorer
from src.reward import CitationRewardEngine, make_trl_reward_func
from src.verifier import DeterministicCitationVerifier


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _filter_supported_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter kwargs to those accepted by `cls.__init__` across TRL versions."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def run_grpo_training(
    preset_name: str = "colab_t4_fast",
    config_path: str = "configs/presets.yaml",
    reward_mode: str = "existence",
    relevance_lambda: Optional[float] = None,
    relevance_backend: str = "embedding",
    output_dir: str = "outputs/run",
    model_name_override: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    save_steps_override: Optional[int] = None,
    resume_adapter_path: Optional[str] = None,
    constant_lr: Optional[float] = None,
    train_start_index: int = 0,
    train_max_questions: int = 1000,
    cache_path: Optional[str] = None,
    mailto: Optional[str] = None,
    seed: int = 42,
) -> str:
    """Launch GRPO + (Q)LoRA fine-tuning and return the final adapter path."""
    cfg = load_config(config_path)
    if preset_name not in cfg["presets"]:
        raise ValueError(f"Unknown preset {preset_name!r}. Available: {list(cfg['presets'].keys())}")

    preset = dict(cfg["presets"][preset_name])
    ver_cfg = cfg["verifier"]
    rew_cfg = cfg["reward"]

    model_name = model_name_override or preset["model_name"]
    max_steps = max_steps_override or preset["max_steps"]
    save_steps = save_steps_override or preset["save_steps"]
    eff_lambda = relevance_lambda if relevance_lambda is not None else float(rew_cfg["relevance_lambda"])

    os.makedirs(output_dir, exist_ok=True)
    cache_file = cache_path or os.path.join(output_dir, "verifier_cache.jsonl")
    reward_log_file = os.path.join(output_dir, "reward_telemetry.jsonl")

    # 1. Load & filter COVID-QA training questions
    print(f"[Data] Loading COVID-QA questions (start={train_start_index}, max={train_max_questions})...")
    train_records = load_covid_qa_train(
        max_questions=train_max_questions,
        start_index=train_start_index,
        seed=seed,
        apply_filter=True,
    )
    train_dataset = Dataset.from_list(train_records)
    print(f"[Data] Loaded {len(train_dataset)} filtered broad-synthesis questions.")

    # 2. Build Verifier + Optional Relevance Scorer + Reward Function
    verifier = DeterministicCitationVerifier(
        mailto=mailto or ver_cfg["mailto"],
        cache_path=cache_file,
        title_threshold=ver_cfg["title_threshold"],
        confidence_threshold=ver_cfg["confidence_threshold"],
        doi_mismatch_cap=ver_cfg["doi_mismatch_cap"],
        crossref_ceiling=ver_cfg["crossref_ceiling"],
        openalex_ceiling=ver_cfg["openalex_ceiling"],
        timeout_seconds=ver_cfg["timeout_seconds"],
        max_retries=ver_cfg["max_retries"],
    )

    rel_scorer = None
    if reward_mode == "relevance":
        # Keep relevance embedding model on CPU when VRAM is tight (16GB T4)
        rel_device = "cpu" if preset.get("use_4bit", False) else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Relevance] Loading {relevance_backend} scorer ({rew_cfg['relevance_model']}) on {rel_device}...")
        rel_scorer = create_relevance_scorer(
            backend=relevance_backend,
            model_name=rew_cfg["relevance_model"],
            device=rel_device,
            question_weight=rew_cfg["question_weight"],
            claim_weight=rew_cfg["claim_weight"],
            min_cos=rew_cfg["relevance_min_cos"],
            max_cos=rew_cfg["relevance_max_cos"],
        )

    reward_engine = CitationRewardEngine(
        verifier=verifier,
        relevance_scorer=rel_scorer,
        reward_mode=reward_mode,
        relevance_lambda=eff_lambda,
        invalid_penalty_weight=rew_cfg["invalid_penalty_weight"],
        uncited_sentence_penalty=rew_cfg["uncited_sentence_penalty"],
        zero_citation_floor=rew_cfg["zero_citation_floor"],
        off_topic_threshold=rew_cfg["off_topic_threshold"],
    )
    reward_func = make_trl_reward_func(reward_engine, log_path=reward_log_file)

    # 3. Load Tokenizer & Base Model (4-bit QLoRA or bf16 LoRA)
    print(f"[Model] Loading tokenizer & model: {model_name} (4-bit={preset['use_4bit']})")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if preset.get("use_4bit", False):
        compute_dtype = torch.bfloat16 if preset.get("bf16", False) else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if preset.get("bf16", False) else torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.use_cache = False
    if preset.get("use_4bit", False):
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(preset.get("gradient_checkpointing", True)),
        )

    peft_config: Optional[LoraConfig] = None
    if resume_adapter_path:
        print(f"[PEFT] Resuming LoRA adapter from {resume_adapter_path} for continuation run...")
        model = PeftModel.from_pretrained(model, resume_adapter_path, is_trainable=True)
    else:
        peft_config = LoraConfig(
            r=preset["lora_r"],
            lora_alpha=preset["lora_alpha"],
            lora_dropout=preset.get("lora_dropout", 0.0),
            target_modules=preset["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )

    # 4. Configure GRPOTrainer (Section 3.3 + TRL cross-version safety)
    lr = constant_lr if constant_lr is not None else float(preset["learning_rate"])
    lr_sched = "constant" if constant_lr is not None else preset["lr_scheduler_type"]

    raw_grpo_kwargs: Dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": lr,
        "lr_scheduler_type": lr_sched,
        "num_generations": int(preset["num_generations"]),
        "per_device_train_batch_size": int(preset["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(preset["gradient_accumulation_steps"]),
        "generation_batch_size": int(preset["num_generations"]),
        "max_prompt_length": int(preset["max_prompt_length"]),
        "max_completion_length": int(preset["max_completion_length"]),
        "temperature": float(preset["temperature"]),
        "top_p": float(preset["top_p"]),
        "beta": float(preset.get("beta", 0.04)),
        "max_steps": int(max_steps),
        "save_steps": int(save_steps),
        "logging_steps": int(preset.get("logging_steps", 5)),
        "bf16": bool(preset.get("bf16", False)),
        "fp16": bool(preset.get("fp16", False)),
        "gradient_checkpointing": bool(preset.get("gradient_checkpointing", True)),
        "optim": "paged_adamw_8bit" if preset.get("use_4bit", False) else "adamw_torch",
        "seed": seed,
        "report_to": "none",
        "save_total_limit": 6,
    }
    grpo_args = GRPOConfig(**_filter_supported_kwargs(GRPOConfig, raw_grpo_kwargs))

    # Save exact experiment manifest for reproducibility
    manifest = {
        "preset": preset_name,
        "model_name": model_name,
        "reward_mode": reward_mode,
        "relevance_lambda": eff_lambda if reward_mode == "relevance" else 0.0,
        "relevance_backend": relevance_backend if reward_mode == "relevance" else None,
        "learning_rate": lr,
        "lr_scheduler_type": lr_sched,
        "max_steps": max_steps,
        "save_steps": save_steps,
        "resume_adapter_path": resume_adapter_path,
        "train_start_index": train_start_index,
        "train_questions": len(train_dataset),
        "seed": seed,
    }
    with open(os.path.join(output_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "reward_funcs": [reward_func],
        "args": grpo_args,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
    }
    # Handle TRL tokenizer kwarg rename (processing_class in newer TRL vs tokenizer in older)
    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**_filter_supported_kwargs(GRPOTrainer, trainer_kwargs))

    print(
        f"[GRPO] Starting training: mode={reward_mode}, lambda={manifest['relevance_lambda']}, "
        f"lr={lr} ({lr_sched}), max_steps={max_steps}, output={output_dir}"
    )
    trainer.train()

    final_dir = os.path.join(output_dir, "final_adapter")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[GRPO] Done! Final adapter saved to: {final_dir}")
    return final_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LLM to reduce citation hallucinations via GRPO.")
    p.add_argument("--preset", type=str, default="colab_t4_fast", choices=["colab_t4_fast", "colab_l4_3b", "a100_8b_paper"])
    p.add_argument("--config", type=str, default="configs/presets.yaml")
    p.add_argument("--reward-mode", type=str, default="existence", choices=["existence", "relevance"])
    p.add_argument("--relevance-lambda", type=float, default=None)
    p.add_argument("--relevance-backend", type=str, default="embedding", choices=["embedding", "lexical"])
    p.add_argument("--output-dir", type=str, default="outputs/grpo_existence")
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=None)
    p.add_argument("--resume-adapter", type=str, default=None, help="Adapter checkpoint for cont750 continuation")
    p.add_argument("--constant-lr", type=float, default=None, help="Set constant LR (e.g. 1.25e-6 for cont750)")
    p.add_argument("--train-start-index", type=int, default=0)
    p.add_argument("--train-max-questions", type=int, default=1000)
    p.add_argument("--cache-path", type=str, default=None)
    p.add_argument("--mailto", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_grpo_training(
        preset_name=args.preset,
        config_path=args.config,
        reward_mode=args.reward_mode,
        relevance_lambda=args.relevance_lambda,
        relevance_backend=args.relevance_backend,
        output_dir=args.output_dir,
        model_name_override=args.model_name,
        max_steps_override=args.max_steps,
        save_steps_override=args.save_steps,
        resume_adapter_path=args.resume_adapter,
        constant_lr=args.constant_lr,
        train_start_index=args.train_start_index,
        train_max_questions=args.train_max_questions,
        cache_path=args.cache_path,
        mailto=args.mailto,
        seed=args.seed,
    )
