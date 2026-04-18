#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train a LoRA SFT customer-support model on cleaned jsonl data.

Expected input format (json/jsonl records):
{
  "instruction": "...",
  "input": "",
  "output": "..."
}

Example:
python train_sft.py \
  --model_dir /root/autodl-fs/models/Qwen/Qwen3___5-4B \
  --data_path sft_dataset.jsonl \
  --exp_name r4_full \
  --lora_r 4
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import time
from typing import Any, Dict

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


SYSTEM_PROMPT = (
    "你是一个专业、耐心、礼貌的电商客服。"
    "请直接输出给用户看的最终中文回复，"
    "不要输出思考过程、分析过程、<think>标签或任何额外说明。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SFT LoRA model for e-commerce customer support.")
    parser.add_argument("--model_dir", type=str, required=True, help="Base model path.")
    parser.add_argument("--data_path", type=str, required=True, help="Cleaned SFT json/jsonl dataset path.")
    parser.add_argument("--exp_name", type=str, default="r4_full", help="Experiment name.")
    parser.add_argument("--output_root", type=str, default="./ablation_runs", help="Checkpoint output root.")
    parser.add_argument("--final_root", type=str, default="./ablation_models", help="Final adapter output root.")
    parser.add_argument("--csv_path", type=str, default="./ablation_results.csv", help="CSV to append experiment results.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        help="LoRA target modules.",
    )
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def build_user_content(example: Dict[str, Any]) -> str:
    instruction = str(example.get("instruction", "")).strip()
    input_text = str(example.get("input", "")).strip()
    return f"{instruction}\n\n补充信息：{input_text}" if input_text else instruction


def clean_possible_think(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("<think>", "").replace("</think>", "")
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def format_chat_text(example: Dict[str, Any]) -> Dict[str, str]:
    user_content = clean_possible_think(build_user_content(example))
    assistant_content = clean_possible_think(str(example.get("output", "")).strip())
    text = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_content}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{assistant_content}<|im_end|>\n"
    )
    return {"text": text}


def load_model_and_tokenizer(model_dir: str, bf16: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    return tokenizer, model


def append_row_to_csv(csv_path: str, row: Dict[str, Any]) -> None:
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()

    output_dir = os.path.join(args.output_root, args.exp_name)
    final_dir = os.path.join(args.final_root, args.exp_name)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    set_all_seeds(args.seed)

    dataset = load_dataset("json", data_files=args.data_path, split="train")
    split_dataset = dataset.train_test_split(test_size=args.val_ratio, seed=args.seed, shuffle=True)
    train_raw = split_dataset["train"]
    val_raw = split_dataset["test"]

    train_dataset = train_raw.map(format_chat_text, remove_columns=train_raw.column_names)
    val_dataset = val_raw.map(format_chat_text, remove_columns=val_raw.column_names)

    tokenizer, model = load_model_and_tokenizer(args.model_dir, args.bf16)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules,
    )

    training_args = SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_length=args.max_length,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=args.bf16,
        fp16=not args.bf16,
        report_to="none",
        lr_scheduler_type="cosine",
        warmup_steps=50,
        save_total_limit=2,
        seed=args.seed,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    trainable_ratio = trainable_params / total_params

    print(f"Experiment: {args.exp_name}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Total params: {total_params:,}")
    print(f"Trainable ratio: {trainable_ratio:.6f}")

    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    trainer.train()
    train_time_sec = time.perf_counter() - start_time

    peak_mem_gb = None
    if torch.cuda.is_available():
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    eval_losses = [x["eval_loss"] for x in trainer.state.log_history if "eval_loss" in x]
    train_losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]

    best_eval_loss = min(eval_losses) if eval_losses else None
    best_ppl = math.exp(best_eval_loss) if best_eval_loss is not None else None
    last_train_loss = train_losses[-1] if train_losses else None

    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved best model to: {final_dir}")

    row = {
        "exp_name": args.exp_name,
        "rank": args.lora_r,
        "target_modules": ",".join(args.target_modules),
        "trainable_params": trainable_params,
        "trainable_ratio": round(trainable_ratio, 6),
        "best_eval_loss": best_eval_loss,
        "best_ppl": best_ppl,
        "last_train_loss": last_train_loss,
        "train_time_sec": round(train_time_sec, 2),
        "peak_mem_gb": round(peak_mem_gb, 2) if peak_mem_gb is not None else "",
    }
    append_row_to_csv(args.csv_path, row)
    print("Appended result to CSV:")
    print(row)


if __name__ == "__main__":
    main()
