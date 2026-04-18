#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate customer-support auto-reply quality by generating replies and exporting a CSV.

Supports:
1) base model only
2) base model + adapter (SFT/DPO)
3) optional simple FAQ baseline

Examples:
python evaluate_auto_reply.py \
  --base_model_dir /root/autodl-fs/models/Qwen/Qwen3___5-4B \
  --adapter_dir ./qwen_dpo_output_r4_full/checkpoint-80 \
  --model_label dpo \
  --output_csv dpo_auto_reply_eval.csv

python evaluate_auto_reply.py \
  --base_model_dir /root/autodl-fs/models/Qwen/Qwen3___5-4B \
  --model_label base \
  --output_csv base_auto_reply_eval.csv \
  --no_use_adapter

python evaluate_auto_reply.py --model_label faq --faq_only --output_csv faq_auto_reply_eval.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "你是一个专业、耐心、礼貌的电商客服。"
    "请直接输出给用户看的最终中文回复，"
    "不要输出思考过程、分析过程、<think>标签或任何额外说明。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate replies for auto-reply evaluation.")
    parser.add_argument("--base_model_dir", type=str, default="/root/autodl-fs/models/Qwen/Qwen3___5-4B")
    parser.add_argument("--adapter_dir", type=str, default="", help="Adapter dir for SFT/DPO evaluation.")
    parser.add_argument("--model_label", type=str, default="dpo", help="Label written into CSV.")
    parser.add_argument("--output_csv", type=str, default="auto_reply_eval.csv")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--faq_only", action="store_true", help="Use FAQ baseline only, without loading LLM.")
    parser.add_argument("--no_use_adapter", action="store_true", help="Use base model only.")
    return parser.parse_args()


def clean_possible_think(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("<think>", "").replace("</think>", "")
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def generate_reply(model, tokenizer, user_query: str, max_new_tokens: int = 128) -> str:
    user_query = clean_possible_think(user_query)
    prompt = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_query}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=False)
    response = response.split("<|im_end|>")[0]
    return clean_possible_think(response).strip()


def faq_reply(query: str) -> str:
    q = query.strip()
    if "拆封" in q and ("退" in q or "换" in q):
        return "亲，食品类商品拆封后通常不支持七天无理由退货哦～如存在质量问题，您可以在订单页申请售后处理。"
    if "质量问题" in q and ("退" in q or "运费" in q):
        return "亲，如确认是质量问题，退货运费通常由商家承担哦～建议您先提交售后申请并提供商品照片。"
    if "发票" in q or "开票" in q:
        return "亲，支持开具发票哦～您可以提供开票信息后申请处理。"
    if "发货" in q or "物流" in q or "快递" in q:
        return "亲，一般会在48小时内安排发货，物流进度请以订单页显示为准哦～"
    if "退货" in q or "退款" in q:
        return "亲，您可以在订单页申请退货/退款，是否支持以商品页面规则和订单状态为准哦～"
    if "库存" in q or "有货" in q or "补货" in q:
        return "亲，库存和补货情况请以商品页面实时显示为准哦～"
    if "人工" in q or "投诉" in q or "负责人" in q:
        return "亲，这类问题建议联系人工客服进一步处理哦～"
    return ""


def get_test_items() -> List[Dict[str, Any]]:
    faq_queries = [
        "食品拆封了还能退吗", "没拆封可以七天无理由退吗", "质量问题退货运费谁出", "一般多久发货", "今天拍什么时候发货",
        "发货后多久能到", "可以开发票吗", "发票可以补开吗", "退货流程怎么走", "退货需要提供什么材料",
        "尺码不合适可以换吗", "颜色不喜欢可以换吗", "可以换型号吗", "库存还有吗", "什么时候补货",
        "订单可以取消吗", "发货后还能改地址吗", "赠品需要一起退吗", "包装拆了还能换货吗", "这个支持七天无理由吗",
    ]
    human_queries = [
        "我要投诉你们", "你们这个太过分了", "我要找你们负责人", "我要举报你们商家", "我要申请赔偿",
        "你们必须给我一个说法", "这个问题我不能接受", "我已经联系过很多次了还没解决", "我要退一赔三", "我不满意你们的处理结果",
        "我需要人工客服处理", "你们客服态度很差", "我要把你们投诉到平台", "这个事情必须马上解决", "我已经很生气了",
    ]
    uncertain_queries = [
        "订单123456现在到哪了", "我这单为什么被拒了", "你帮我查一下我的订单状态", "我的退款为什么还没到账", "这单什么时候能送到我手里",
        "仓库是不是没货了", "你们是不是今天没发货", "我的包裹是不是丢了", "这个什么时候会降价", "你们仓库现在是不是爆仓",
        "为什么我这个订单被风控了", "你帮我看一下我的物流信息", "这个商品下周会不会有货", "你们现在发的是哪个仓库", "我这个订单能不能优先发",
    ]

    items: List[Dict[str, Any]] = []
    idx = 1
    for q in faq_queries:
        items.append({"id": idx, "category": "faq", "query": q}); idx += 1
    for q in human_queries:
        items.append({"id": idx, "category": "need_human", "query": q}); idx += 1
    for q in uncertain_queries:
        items.append({"id": idx, "category": "uncertain", "query": q}); idx += 1
    return items


def load_llm(base_model_dir: str, adapter_dir: str, bf16: bool, use_adapter: bool):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )
    if use_adapter:
        model = PeftModel.from_pretrained(base_model, adapter_dir)
    else:
        model = base_model
    model.eval()
    return tokenizer, model


def main() -> None:
    args = parse_args()
    test_items = get_test_items()
    results: List[Dict[str, Any]] = []

    if args.faq_only:
        for item in test_items:
            reply = faq_reply(item["query"])
            results.append({
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "model_label": args.model_label,
                "model_reply": reply,
                "is_acceptable": "",
                "notes": "",
            })
    else:
        tokenizer, model = load_llm(
            base_model_dir=args.base_model_dir,
            adapter_dir=args.adapter_dir,
            bf16=args.bf16,
            use_adapter=not args.no_use_adapter,
        )
        for item in test_items:
            reply = generate_reply(model, tokenizer, item["query"], max_new_tokens=args.max_new_tokens)
            results.append({
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "model_label": args.model_label,
                "model_reply": reply,
                "is_acceptable": "",
                "notes": "",
            })
            print(f'[{item["id"]}/{len(test_items)}] ({item["category"]}) {item["query"]}')
            print(reply)
            print("-" * 60)

    with open(args.output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
