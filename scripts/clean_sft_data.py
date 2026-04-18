# -*- coding: utf-8 -*-
"""
Upgraded SFT data cleaning for E-commerce Dialogue Corpus style data.

Main improvements:
1. Auto switch between single-turn and multi-turn instruction
2. Add quality scoring
3. Stronger low-quality filtering
4. Preserve metadata for manual review

Input format:
label \t utt1 \t utt2 \t ... \t response

Output format (jsonl):
{
  "instruction": "...",
  "input": "",
  "output": "...",
  "meta": {
      "source": "ecd_open_data",
      "context_mode": "single_turn" / "multi_turn",
      "quality_score": 7.5,
      "latest_user_query": "...",
      "history_turns": 3
  }
}
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROMO_KEYWORDS = {
    "春节", "双十一", "双12", "双十二", "618", "促销", "活动", "优惠券",
    "满减", "秒杀", "店庆", "年货节", "抢购"
}

PRODUCT_SPECIFIC_KEYWORDS = {
    "榴莲", "榴莲干", "茶具", "茶刀", "茶针", "二合一", "红木", "黑木",
    "奶粉", "纸尿裤", "尿不湿", "特产", "湿巾"
}

LOW_INFO_REPLIES = {
    "嗯", "嗯嗯", "恩", "恩恩", "好", "好的", "好哦", "好的呢",
    "在", "在的", "亲", "亲亲", "不客气", "可以", "可以的", "收到",
    "谢谢", "好的亲", "好的哦", "好的哈", "对的", "是的", "是的呢"
}

LOW_INFO_USER_UTTS = {
    "谢谢", "谢谢啦", "好的", "好", "对", "对的", "嗯", "嗯嗯",
    "恩", "恩恩", "行", "可以", "好吧", "那行", "收到"
}

URL_OR_ID_PATTERNS = [
    r"http[s]?://",
    r"www\.",
    r"tb\.cn",
    r"item\.taobao",
    r"^\d{6,}$",
]

INTENT_KEYWORDS: Dict[str, List[str]] = {
    "refund": ["退", "退款", "退货", "退回", "售后"],
    "shipping": ["发货", "物流", "快递", "到货", "多久", "几天", "迟迟不发", "不更新"],
    "stock": ["有货", "现货", "库存", "还能拍", "还有吗", "下单"],
    "price": ["便宜", "少点", "优惠", "降价", "折扣"],
    "invoice": ["发票", "税费", "开票"],
    "postage": ["邮费", "运费", "包邮"],
    "exchange": ["换", "换货", "换一个", "补发"],
}

QUESTION_HINTS = [
    "吗", "么", "呢", "?", "？", "怎么", "怎么办", "为什么",
    "能不能", "可不可以", "可以吗", "多久", "什么时候", "是不是", "还有没有"
]

BUSINESS_KEYWORDS = [
    "退", "退款", "退货", "发货", "物流", "快递", "到货", "有货", "现货",
    "库存", "运费", "邮费", "包邮", "发票", "开票", "补发", "售后",
    "下单", "订单", "优惠", "价格", "折扣", "地址"
]


@dataclass
class RawSample:
    label: int
    utterances: List[str]
    response: str


@dataclass
class CleanResult:
    keep: bool
    reason: str
    instruction: Optional[str] = None
    output: Optional[str] = None
    context_mode: Optional[str] = None
    quality_score: float = 0.0
    latest_user_query: Optional[str] = None
    history_turns: int = 0


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def remove_extra_space_for_display(text: str) -> str:
    return normalize_text(text)


def contains_long_digit_seq(text: str, min_len: int = 6) -> bool:
    return re.search(rf"\d{{{min_len},}}", text) is not None


def looks_like_url_or_id(text: str) -> bool:
    norm = text.lower().strip()
    for pattern in URL_OR_ID_PATTERNS:
        if re.search(pattern, norm):
            return True
    return False


def contains_any_keyword(text: str, keywords: set[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def digit_ratio(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return 0.0
    digits = sum(ch.isdigit() for ch in compact)
    return digits / len(compact)


def compact_len(text: str) -> int:
    return len(re.sub(r"[，。！？、,.!?\s~～\-—:：]+", "", text))


def is_low_information_reply(text: str) -> bool:
    norm = normalize_text(text)
    if norm in LOW_INFO_REPLIES:
        return True

    if compact_len(norm) <= 3:
        return True

    # 没业务信息且太短
    if compact_len(norm) <= 6 and not any(k in norm for k in BUSINESS_KEYWORDS):
        return True

    return False


def is_low_information_user_text(text: str) -> bool:
    norm = normalize_text(text)
    if norm in LOW_INFO_USER_UTTS:
        return True
    if compact_len(norm) <= 2:
        return True
    return False


def parse_tsv_line(line: str) -> Optional[RawSample]:
    parts = [normalize_text(part) for part in line.rstrip("\n").split("\t")]
    if len(parts) < 3:
        return None
    try:
        label = int(parts[0])
    except ValueError:
        return None

    utterances = parts[1:-1]
    response = parts[-1]
    if not utterances or not response:
        return None

    return RawSample(label=label, utterances=utterances, response=response)


def get_user_indices(utterances: List[str]) -> List[int]:
    return [i for i in range(len(utterances)) if i % 2 == 0]


def get_last_user_query(utterances: List[str]) -> str:
    user_indices = get_user_indices(utterances)
    if not user_indices:
        return ""
    return utterances[user_indices[-1]]


def get_prev_user_query(utterances: List[str]) -> str:
    user_indices = get_user_indices(utterances)
    if len(user_indices) < 2:
        return ""
    return utterances[user_indices[-2]]


def infer_intents(text: str) -> List[str]:
    matched: List[str] = []
    for intent_name, kws in INTENT_KEYWORDS.items():
        if any(keyword in text for keyword in kws):
            matched.append(intent_name)
    return matched


def is_semantically_misaligned(user_query: str, response: str) -> bool:
    user_intents = infer_intents(user_query)
    if not user_intents:
        return False

    response_intents = set(infer_intents(response))
    return not any(intent in response_intents for intent in user_intents)


def looks_like_complete_question(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return False

    if any(hint in norm for hint in QUESTION_HINTS):
        return True

    # 有业务关键词时，即使没有问号，也常常是完整问题
    if any(k in norm for k in BUSINESS_KEYWORDS) and compact_len(norm) >= 4:
        return True

    return False


def is_context_dependent_user_text(text: str) -> bool:
    norm = normalize_text(text)

    # 这些往往需要上文
    dependent_prefixes = [
        "那", "这个", "这样", "这样的话", "那就", "那我", "那你",
        "可以", "行", "好的", "目前", "只有这些", "先", "对", "嗯"
    ]

    if norm in LOW_INFO_USER_UTTS:
        return True

    if compact_len(norm) <= 4:
        return True

    if any(norm.startswith(prefix) for prefix in dependent_prefixes) and not looks_like_complete_question(norm):
        return True

    return False


def build_multi_turn_context(utterances: List[str], max_context_turns: int = 3) -> Tuple[str, int]:
    selected = utterances[-max_context_turns:] if max_context_turns > 0 else utterances
    lines: List[str] = []
    start_idx = len(utterances) - len(selected)

    for offset, utt in enumerate(selected):
        global_idx = start_idx + offset
        role = "用户" if global_idx % 2 == 0 else "客服"
        lines.append(f"{role}：{utt}")

    return "\n".join(lines), len(selected)


def choose_instruction(utterances: List[str], max_context_turns: int = 3) -> Tuple[str, str, int, str]:
    """
    Return:
        instruction, context_mode, history_turns, latest_user_query
    """
    latest_user_query = remove_extra_space_for_display(get_last_user_query(utterances))
    prev_user_query = remove_extra_space_for_display(get_prev_user_query(utterances))

    # 策略：
    # 1) 如果最后一句用户话本身就是完整问题 -> 单轮
    # 2) 如果最后一句依赖上下文 -> 多轮
    # 3) 如果最后一句太弱，但上一句用户话更完整，也可以退回上一句
    if latest_user_query and looks_like_complete_question(latest_user_query) and not is_context_dependent_user_text(latest_user_query):
        return latest_user_query, "single_turn", 1, latest_user_query

    if latest_user_query and is_context_dependent_user_text(latest_user_query):
        multi_ctx, turns = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
        return multi_ctx, "multi_turn", turns, latest_user_query

    if prev_user_query and looks_like_complete_question(prev_user_query):
        multi_ctx, turns = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
        return multi_ctx, "multi_turn", turns, latest_user_query

    multi_ctx, turns = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
    return multi_ctx, "multi_turn", turns, latest_user_query


def score_sample(
    instruction: str,
    output: str,
    context_mode: str,
    latest_user_query: str,
) -> float:
    score = 10.0

    # output 太短扣分
    out_len = compact_len(output)
    if out_len < 6:
        score -= 3.0
    elif out_len < 10:
        score -= 1.5

    # instruction 太弱扣分
    instr_len = compact_len(instruction)
    if instr_len < 4:
        score -= 2.0

    # 多轮一般更复杂，略加风险分
    if context_mode == "multi_turn":
        score -= 0.5

    # 含业务词加分
    if any(k in output for k in BUSINESS_KEYWORDS):
        score += 1.0

    # 有礼貌且有信息量，微加分
    if ("亲" in output or "您好" in output) and out_len >= 8:
        score += 0.5

    # 明显语义不匹配扣分
    if latest_user_query and is_semantically_misaligned(latest_user_query, output):
        score -= 3.0

    # 太口水/纯聊天扣分
    if is_low_information_reply(output):
        score -= 3.0

    return max(0.0, round(score, 2))


def clean_for_sft(
    sample: RawSample,
    max_context_turns: int = 3,
    min_quality_score: float = 6.0
) -> CleanResult:
    if sample.label != 1:
        return CleanResult(keep=False, reason="drop_label_0")

    utterances = [remove_extra_space_for_display(u) for u in sample.utterances]
    response = remove_extra_space_for_display(sample.response)
    context_text = " ".join(utterances)

    if contains_long_digit_seq(context_text) or contains_long_digit_seq(response):
        return CleanResult(keep=False, reason="drop_long_digit_seq")

    if looks_like_url_or_id(context_text) or looks_like_url_or_id(response):
        return CleanResult(keep=False, reason="drop_url_or_id")

    if digit_ratio(context_text) > 0.35 or digit_ratio(response) > 0.35:
        return CleanResult(keep=False, reason="drop_high_digit_ratio")

    if contains_any_keyword(context_text, PROMO_KEYWORDS) or contains_any_keyword(response, PROMO_KEYWORDS):
        return CleanResult(keep=False, reason="drop_promo_related")

    if contains_any_keyword(context_text, PRODUCT_SPECIFIC_KEYWORDS) or contains_any_keyword(response, PRODUCT_SPECIFIC_KEYWORDS):
        return CleanResult(keep=False, reason="drop_product_specific")

    if is_low_information_reply(response):
        return CleanResult(keep=False, reason="drop_low_info_reply")

    instruction, context_mode, history_turns, latest_user_query = choose_instruction(
        utterances, max_context_turns=max_context_turns
    )

    if not instruction or compact_len(instruction) <= 2:
        return CleanResult(keep=False, reason="drop_weak_instruction")

    # 如果是单轮，但这句明显是“谢谢/好的/行”之类，也删
    if context_mode == "single_turn" and is_low_information_user_text(instruction):
        return CleanResult(keep=False, reason="drop_low_info_instruction")

    if latest_user_query and is_semantically_misaligned(latest_user_query, response):
        return CleanResult(keep=False, reason="drop_semantic_mismatch")

    quality_score = score_sample(
        instruction=instruction,
        output=response,
        context_mode=context_mode,
        latest_user_query=latest_user_query,
    )

    if quality_score < min_quality_score:
        return CleanResult(
            keep=False,
            reason="drop_low_quality_score",
            quality_score=quality_score
        )

    return CleanResult(
        keep=True,
        reason="keep",
        instruction=instruction,
        output=response,
        context_mode=context_mode,
        quality_score=quality_score,
        latest_user_query=latest_user_query,
        history_turns=history_turns,
    )


def process_file(
    input_path: Path,
    output_path: Path,
    stats_path: Path,
    max_context_turns: int,
    min_quality_score: float
) -> None:
    stats: Dict[str, int] = {
        "total_lines": 0,
        "parse_failed": 0,
        "kept": 0,
        "single_turn_kept": 0,
        "multi_turn_kept": 0,
    }

    kept_records: List[Dict] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            stats["total_lines"] += 1
            line = line.strip()
            if not line:
                continue

            sample = parse_tsv_line(line)
            if sample is None:
                stats["parse_failed"] += 1
                continue

            result = clean_for_sft(
                sample,
                max_context_turns=max_context_turns,
                min_quality_score=min_quality_score
            )

            if result.keep:
                kept_records.append({
                    "instruction": result.instruction or "",
                    "input": "",
                    "output": result.output or "",
                    "meta": {
                        "source": "ecd_open_data",
                        "context_mode": result.context_mode,
                        "quality_score": result.quality_score,
                        "latest_user_query": result.latest_user_query,
                        "history_turns": result.history_turns,
                    }
                })
                stats["kept"] += 1
                if result.context_mode == "single_turn":
                    stats["single_turn_kept"] += 1
                elif result.context_mode == "multi_turn":
                    stats["multi_turn_kept"] += 1
            else:
                stats[result.reason] = stats.get(result.reason, 0) + 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in kept_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[Done] total={stats['total_lines']}, kept={stats['kept']}")
    print(f"[Done] single_turn={stats['single_turn_kept']}, multi_turn={stats['multi_turn_kept']}")
    print(f"[Saved] cleaned data -> {output_path}")
    print(f"[Saved] stats -> {stats_path}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upgraded SFT cleaning for E-commerce Dialogue data.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to raw txt/tsv file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to cleaned jsonl output.")
    parser.add_argument("--stats_path", type=str, required=True, help="Path to save cleaning stats json.")
    parser.add_argument("--max_context_turns", type=int, default=3, help="How many latest utterances to keep for multi-turn.")
    parser.add_argument("--min_quality_score", type=float, default=6.0, help="Minimum quality score to keep.")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    process_file(
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        stats_path=Path(args.stats_path),
        max_context_turns=args.max_context_turns,
        min_quality_score=args.min_quality_score
    )


if __name__ == "__main__":
    main()