"""
Evaluation Runner on Held-Out MedAESQA (40 questions x G=4 rollouts = 160 rollouts).

Generates rollouts from either:
  - An untrained base LLM (baseline), OR
  - A base LLM + LoRA/GRPO checkpoint adapter (Existence-GRPO or Relevance-GRPO)

Then runs the Deterministic Citation Verifier + Relevance Scorer + Full Six-Part
Audit and saves:
  - `rollouts.jsonl` (every generated completion + verified citation details)
  - `audit_summary.json` (all aggregate, audit, mechanistic, and behavioral metrics)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.audit import run_full_audit
from src.data import load_medaesqa_eval
from src.relevance import create_relevance_scorer
from src.reward import CitationRewardEngine
from src.verifier import DeterministicCitationVerifier


def load_eval_model(
    model_name: str,
    adapter_path: Optional[str] = None,
    use_4bit: bool = True,
    bf16: bool = False,
):
    """Load base model (and optional LoRA adapter) for batched rollout generation."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: Dict[str, Any] = {"device_map": "auto"}
    if use_4bit:
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter_path:
        print(f"[Eval] Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_rollouts_for_question(
    model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    num_rollouts: int = 4,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> List[str]:
    """Sample G independent rollouts for one MedAESQA question."""
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_rollouts,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    completions: List[str] = []
    for seq in outputs:
        gen_tokens = seq[prompt_len:]
        completions.append(tokenizer.decode(gen_tokens, skip_special_tokens=True).strip())
    return completions


def evaluate_checkpoint(
    model_name: str,
    output_dir: str,
    adapter_path: Optional[str] = None,
    config_path: str = "configs/presets.yaml",
    num_questions: int = 40,
    num_rollouts: int = 4,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
    use_4bit: bool = True,
    bf16: bool = False,
    relevance_backend: str = "embedding",
    relevance_lambda: float = 0.8,
    cache_path: Optional[str] = None,
    mailto: Optional[str] = None,
    medaesqa_json: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full MedAESQA evaluation and save detailed JSONL + audit summary JSON."""
    torch.manual_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ver_cfg = cfg["verifier"]
    rew_cfg = cfg["reward"]

    questions = load_medaesqa_eval(
        max_questions=num_questions,
        local_json_path=medaesqa_json,
        allow_fallback=True,
    )
    print(f"[Eval] Loaded {len(questions)} MedAESQA questions (source={questions[0]['source']}).")

    # Initialize verifier & relevance scorer (always score BOTH existence & relevance!)
    verifier = DeterministicCitationVerifier(
        mailto=mailto or ver_cfg["mailto"],
        cache_path=cache_path or os.path.join(output_dir, "verifier_cache.jsonl"),
        title_threshold=ver_cfg["title_threshold"],
        confidence_threshold=ver_cfg["confidence_threshold"],
        doi_mismatch_cap=ver_cfg["doi_mismatch_cap"],
        crossref_ceiling=ver_cfg["crossref_ceiling"],
        openalex_ceiling=ver_cfg["openalex_ceiling"],
        timeout_seconds=ver_cfg["timeout_seconds"],
        max_retries=ver_cfg["max_retries"],
    )
    rel_scorer = create_relevance_scorer(
        backend=relevance_backend,
        model_name=rew_cfg["relevance_model"],
        device="cpu" if use_4bit else ("cuda" if torch.cuda.is_available() else "cpu"),
        question_weight=rew_cfg["question_weight"],
        claim_weight=rew_cfg["claim_weight"],
        min_cos=rew_cfg["relevance_min_cos"],
        max_cos=rew_cfg["relevance_max_cos"],
    )
    engine = CitationRewardEngine(
        verifier=verifier,
        relevance_scorer=rel_scorer,
        reward_mode="relevance",
        relevance_lambda=relevance_lambda,
        invalid_penalty_weight=rew_cfg["invalid_penalty_weight"],
        uncited_sentence_penalty=rew_cfg["uncited_sentence_penalty"],
        zero_citation_floor=rew_cfg["zero_citation_floor"],
        off_topic_threshold=rew_cfg["off_topic_threshold"],
    )

    model, tokenizer = load_eval_model(
        model_name=model_name,
        adapter_path=adapter_path,
        use_4bit=use_4bit,
        bf16=bf16,
    )

    rollout_records: List[Dict[str, Any]] = []
    rollouts_path = os.path.join(output_dir, "rollouts.jsonl")

    with open(rollouts_path, "w", encoding="utf-8") as fout:
        for q_item in tqdm(questions, desc="Evaluating MedAESQA"):
            completions = generate_rollouts_for_question(
                model=model,
                tokenizer=tokenizer,
                messages=q_item["prompt"],
                num_rollouts=num_rollouts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            for r_idx, comp in enumerate(completions):
                ev = engine.evaluate_rollout(q_item["question"], comp)
                rec = ev.to_dict()
                rec["question_id"] = q_item["id"]
                rec["rollout_index"] = r_idx
                rollout_records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    audit_exist = run_full_audit(
        rollout_records,
        reward_key="existence_reward",
        off_topic_threshold=rew_cfg["off_topic_threshold"],
    )
    audit_rel = run_full_audit(
        rollout_records,
        reward_key="relevance_reward",
        off_topic_threshold=rew_cfg["off_topic_threshold"],
    )

    full_report = {
        "model_name": model_name,
        "adapter_path": adapter_path,
        "num_questions": len(questions),
        "num_rollouts_per_question": num_rollouts,
        "audit_existence_reward": audit_exist,
        "audit_relevance_reward": audit_rel,
    }
    summary_path = os.path.join(output_dir, "audit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    s = audit_exist["summary"]
    b = audit_exist["behavioral"]
    print("\n================ MedAESQA Evaluation Summary ================")
    print(f"Rollouts           : {audit_exist['num_rollouts']}")
    print(f"R_exist (Eq. 1)    : {s['mean_existence_reward']:.4f} +/- {s['sem_existence_reward']:.4f}")
    print(f"R_rel (Novelty)    : {s['mean_relevance_reward']:.4f} +/- {s['sem_relevance_reward']:.4f}")
    print(f"Hallucination Rate : {s['hallucination_rate'] * 100:.2f}% ({s['total_valid_refs']}/{s['total_refs']} valid)")
    print(f"Refs / Rollout     : {s['refs_per_rollout']:.2f}")
    print(f"Mean Relevance     : {s['mean_valid_relevance']:.3f} (Off-topic valid: {s['off_topic_valid_rate'] * 100:.1f}%)")
    print(f"Explicit DOI Rate  : {b['explicit_doi_rate'] * 100:.1f}%")
    print(f"Saved summary to   : {summary_path}")
    print("=============================================================\n")
    return full_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate baseline or GRPO checkpoint on MedAESQA.")
    p.add_argument("--model-name", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--config", type=str, default="configs/presets.yaml")
    p.add_argument("--num-questions", type=int, default=40)
    p.add_argument("--num-rollouts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--use-4bit", action="store_true", default=True)
    p.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--relevance-backend", type=str, default="embedding", choices=["embedding", "lexical"])
    p.add_argument("--relevance-lambda", type=float, default=0.8)
    p.add_argument("--cache-path", type=str, default=None)
    p.add_argument("--mailto", type=str, default=None)
    p.add_argument("--medaesqa-json", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        model_name=args.model_name,
        output_dir=args.output_dir,
        adapter_path=args.adapter_path,
        config_path=args.config,
        num_questions=args.num_questions,
        num_rollouts=args.num_rollouts,
        max_new_tokens=args.max_new_tokens,
        use_4bit=args.use_4bit,
        bf16=args.bf16,
        relevance_backend=args.relevance_backend,
        relevance_lambda=args.relevance_lambda,
        cache_path=args.cache_path,
        mailto=args.mailto,
        medaesqa_json=args.medaesqa_json,
        seed=args.seed,
    )
