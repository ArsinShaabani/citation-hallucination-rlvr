# اسکریپت آموزش مدل با الگوریتم GRPO و آداپتور (Q)LoRA
# پشتیبانی از هر دو حالت پاداش: existence (مقاله اصلی) و relevance (نوآوری ما)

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


def _keep_valid_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    # فیلتر کردن آرگومان‌های سازگار با نسخه نصب‌شده TRL روی Colab/Kaggle
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def run_grpo_training(
    preset_name: str = "colab_t4_fast",
    config_path: str = "configs/presets.yaml",
    reward_mode: str = "existence",
    relevance_lambda: Optional[float] = None,
    relevance_backend: str = "cross_encoder",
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
    cfg = load_config(config_path)
    preset = dict(cfg["presets"][preset_name])
    ver_cfg = cfg["verifier"]
    rew_cfg = cfg["reward"]

    model_name = model_name_override or preset["model_name"]
    max_steps = max_steps_override or preset["max_steps"]
    save_steps = save_steps_override or preset["save_steps"]
    eff_lambda = relevance_lambda if relevance_lambda is not None else float(rew_cfg["relevance_lambda"])

    # اگر کارت گرافیک حافظه کمتر از 32GB داشته باشد (مثل L4-24GB)، برای جلوگیری از OOM خودکار QLoRA 4-bit فعال می‌شود
    if torch.cuda.is_available() and not preset.get("use_4bit", False):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 32.0:
            print(f"[Auto] حافظه GPU برابر {vram_gb:.1f}GB است؛ فعال‌سازی خودکار 4-bit QLoRA (bf16) برای جلوگیری از OOM.")
            preset["use_4bit"] = True
            if max_steps > 80:
                print(f"[Auto] تنظیم گام‌های آموزش از {max_steps} به 80 روی کارت 24GB برای تکمیل مطمئن هر دو آزمایش.")
                max_steps = 80

    os.makedirs(output_dir, exist_ok=True)
    cache_file = cache_path or os.path.join(output_dir, "verifier_cache.jsonl")
    reward_log = os.path.join(output_dir, "reward_telemetry.jsonl")

    # 1. بارگذاری و فیلتر کردن سؤالات آموزشی COVID-QA
    print(f"[Data] بارگذاری COVID-QA (start={train_start_index}, max={train_max_questions})...")
    train_data = load_covid_qa_train(
        max_questions=train_max_questions,
        start_index=train_start_index,
        seed=seed,
        apply_filter=True,
    )
    train_dataset = Dataset.from_list(train_data)
    print(f"[Data] تعداد سؤالات آماده آموزش: {len(train_dataset)}")

    # 2. ساخت اعتبارسنج قطعی و (در حالت relevance) امتیازدهنده ارتباط معنایی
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
        # در حالت 4-bit مدل Embedding را روی CPU می‌گذاریم تا حافظه GPU برای GRPO آزاد بماند
        rel_device = "cpu" if preset.get("use_4bit", False) else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Relevance] بارگذاری مدل {rew_cfg['relevance_model']} روی {rel_device}...")
        rel_scorer = create_relevance_scorer(
            backend=relevance_backend,
            model_name=rew_cfg["relevance_model"],
            device=rel_device,
            question_weight=rew_cfg["question_weight"],
            claim_weight=rew_cfg["claim_weight"],
            min_cos=rew_cfg["relevance_min_cos"],
            max_cos=rew_cfg["relevance_max_cos"],
        )

    engine = CitationRewardEngine(
        verifier=verifier,
        relevance_scorer=rel_scorer,
        reward_mode=reward_mode,
        relevance_lambda=eff_lambda,
        invalid_penalty_weight=rew_cfg["invalid_penalty_weight"],
        uncited_sentence_penalty=rew_cfg["uncited_sentence_penalty"],
        zero_citation_floor=rew_cfg["zero_citation_floor"],
        off_topic_threshold=rew_cfg["off_topic_threshold"],
    )
    reward_func = make_trl_reward_func(engine, log_path=reward_log)

    # 3. بارگذاری مدل پایه و توکنایزر (با کوانتیزاسیون 4-bit یا دقت bf16)
    print(f"[Model] بارگذاری {model_name} (4-bit={preset['use_4bit']})...")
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
        # آماده‌سازی مدل کوانتیزه‌شده برای یادگیری گرادیان با QLoRA
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(preset.get("gradient_checkpointing", True))
        )

    # تنظیم LoRA (یا ادامه آموزش از چک‌پوینت قبلی برای آزمایش cont750)
    peft_config: Optional[LoraConfig] = None
    if resume_adapter_path:
        print(f"[PEFT] ادامه آموزش از آداپتور: {resume_adapter_path}")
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

    # 4. تنظیم پارامترهای GRPOTrainer
    lr = constant_lr if constant_lr is not None else float(preset["learning_rate"])
    lr_sched = "constant" if constant_lr is not None else preset["lr_scheduler_type"]

    grpo_kwargs = {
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
    grpo_args = GRPOConfig(**_keep_valid_kwargs(GRPOConfig, grpo_kwargs))

    # ذخیره مشخصات کامل اجرا برای بازتولیدپذیری و گزارش نهایی
    manifest = {
        "preset": preset_name,
        "model_name": model_name,
        "reward_mode": reward_mode,
        "relevance_lambda": eff_lambda if reward_mode == "relevance" else 0.0,
        "learning_rate": lr,
        "lr_scheduler_type": lr_sched,
        "max_steps": max_steps,
        "save_steps": save_steps,
        "resume_adapter_path": resume_adapter_path,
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
    if "processing_class" in inspect.signature(GRPOTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**_keep_valid_kwargs(GRPOTrainer, trainer_kwargs))

    print(f"[GRPO] شروع آموزش | mode={reward_mode} | lr={lr} ({lr_sched}) | steps={max_steps}")
    trainer.train()

    final_dir = os.path.join(output_dir, "final_adapter")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[GRPO] آموزش تمام شد. آداپتور نهایی در {final_dir} ذخیره شد.")
    return final_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="آموزش GRPO برای کاهش توهم ارجاع در LLM")
    p.add_argument("--preset", type=str, default="colab_t4_fast", choices=["colab_t4_fast", "colab_l4_3b", "a100_8b_paper"])
    p.add_argument("--config", type=str, default="configs/presets.yaml")
    p.add_argument("--reward-mode", type=str, default="existence", choices=["existence", "relevance"])
    p.add_argument("--relevance-lambda", type=float, default=None)
    p.add_argument("--relevance-backend", type=str, default="cross_encoder", choices=["cross_encoder", "embedding", "lexical"])
    p.add_argument("--output-dir", type=str, default="outputs/grpo_existence")
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=None)
    p.add_argument("--resume-adapter", type=str, default=None)
    p.add_argument("--constant-lr", type=float, default=None)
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
