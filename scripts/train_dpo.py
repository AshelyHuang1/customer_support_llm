#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train a DPO adapter starting from a base model + SFT adapter.

Expected DPO dataset format:
{"prompt": "...", "chosen": "...", "rejected": "..."}
"""

from __future__ import annotations

import argparse
import os

import torch
from datasets import load_dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DPO model for e-commerce customer support.")
    parser.add_argument("--base_model_dir", type=str, required=True, help="Base model path.")
    parser.add_argument("--sft_checkpoint", type=str, required=True, help="SFT adapter directory.")
    parser.add_argument("--dpo_data_path", type=str, required=True, help="Cleaned DPO json/jsonl dataset path.")
    parser.add_argument("--output_dir", type=str, default="./qwen_dpo_output_r4_full")
    parser.add_argument("--final_dir", type=str, default="./qwen_dpo_final_r4_full")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-6)
    parser.add_argument("--max_steps", type=int, default=120)
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument("--logging_steps", type=int, default=10)
    return parser.parse_args()


def load_model_and_tokenizer(base_model_dir: str, sft_checkpoint: str, bf16: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base_model = prepare_model_for_kbit_training(base_model)
    base_model.config.use_cache = False

    model = PeftModel.from_pretrained(base_model, sft_checkpoint, is_trainable=True)
    return tokenizer, model


def main() -> None:
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.final_dir, exist_ok=True)

    tokenizer, model = load_model_and_tokenizer(args.base_model_dir, args.sft_checkpoint, args.bf16)
    print("Loaded base model + SFT adapter for DPO.")

    dataset = load_dataset("json", data_files=args.dpo_data_path, split="train")
    print("Dataset sample:")
    print(dataset[0])

    training_args = DPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        bf16=args.bf16,
        fp16=not args.bf16,
        report_to="none",
        gradient_checkpointing=False,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    trainer.save_model(args.final_dir)
    tokenizer.save_pretrained(args.final_dir)
    print(f"Saved DPO model to: {args.final_dir}")


if __name__ == "__main__":
    main()
