# -*- coding: utf-8 -*-
"""
Clean E-commerce Dialogue Corpus style data into DPO format.

Input format:
label \t utt1 \t utt2 \t ... \t response

Output format:
{
  "prompt": "...",
  "chosen": "...",
  "rejected": "...",
  "meta": {
      "source": "ecd_open_data",
      "context_mode": "single_turn" / "multi_turn",
      "quality_score": 8.5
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
    "奶粉", "纸尿裤", "尿不湿", "特产", "湿巾", "西瓜子", "青团", "芒果干"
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
    "price": ["便宜", "少点", "优惠", "降价", "折扣", "差价"],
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
    "下单", "订单", "优惠", "价格", "折扣", "地址", "差价"
]

WEAK_REJECTED_PATTERNS = {
    "对的", "好的", "嗯嗯", "可以的", "亲", "收到", "再等等", "稍等", "不客气",
    "对 的 亲", "好 的", "好的呢", "好的哦"
}


@dataclass
class RawSample:
    label: int
    utterances: List[str]
    response: str


@dataclass
class PairResult:
    keep: bool
    reason: str
    prompt: Optional[str] = None
    chosen: Optional[str] = None
    rejected: Optional[str] = None
    context_mode: Optional[str] = None
    quality_score: float = 0.0


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def compact_len(text: str) -> int:
    return len(re.sub(r"[，。！？、,.!?\s~～\-—:：]+", "", text))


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


def is_low_information_reply(text: str) -> bool:
    norm = normalize_text(text)
    if norm in LOW_INFO_REPLIES:
        return True
    if compact_len(norm) <= 3:
        return True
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


def looks_like_complete_question(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return False

    if any(hint in norm for hint in QUESTION_HINTS):
        return True

    if any(k in norm for k in BUSINESS_KEYWORDS) and compact_len(norm) >= 4:
        return True

    return False


def is_context_dependent_user_text(text: str) -> bool:
    norm = normalize_text(text)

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


def choose_prompt(utterances: List[str], max_context_turns: int = 3) -> Tuple[str, str, str]:
    latest_user_query = normalize_text(get_last_user_query(utterances))
    prev_user_query = normalize_text(get_prev_user_query(utterances))

    if latest_user_query and looks_like_complete_question(latest_user_query) and not is_context_dependent_user_text(latest_user_query):
        return latest_user_query, "single_turn", latest_user_query

    if latest_user_query and is_context_dependent_user_text(latest_user_query):
        multi_ctx, _ = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
        return multi_ctx, "multi_turn", latest_user_query

    if prev_user_query and looks_like_complete_question(prev_user_query):
        multi_ctx, _ = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
        return multi_ctx, "multi_turn", latest_user_query

    multi_ctx, _ = build_multi_turn_context(utterances, max_context_turns=max_context_turns)
    return multi_ctx, "multi_turn", latest_user_query


def is_question_like_response(text: str) -> bool:
    norm = normalize_text(text)
    if any(hint in norm for hint in QUESTION_HINTS):
        return True
    question_patterns = ["哪个", "什么味", "什么颜色", "几份", "多少个", "多少支", "哪种"]
    return any(p in norm for p in question_patterns)


def difference_is_meaningful(chosen: str, rejected: str) -> bool:
    chosen = normalize_text(chosen)
    rejected = normalize_text(rejected)

    if chosen == rejected:
        return False

    if compact_len(chosen) - compact_len(rejected) >= 6:
        return True

    if any(p in rejected for p in WEAK_REJECTED_PATTERNS):
        return True

    chosen_has_business = any(k in chosen for k in BUSINESS_KEYWORDS)
    rejected_has_business = any(k in rejected for k in BUSINESS_KEYWORDS)
    if chosen_has_business and not rejected_has_business:
        return True

    return False


# ===== 新增规则 1：过滤太弱的 chosen =====
def is_weak_chosen(text: str) -> bool:
    norm = normalize_text(text)

    weak_patterns = [
        "好的", "好 的", "亲退了", "尽快 给 您 发出", "小店 尽快 给 您 发出",
        "稍等一下", "不客气", "好的 亲", "嗯嗯", "对的", "收到", "亲 退 了"
    ]

    if compact_len(norm) < 8:
        return True

    if any(p in norm for p in weak_patterns):
        return True

    return False


# ===== 新增规则 2：过滤尾巴句 / 弱 prompt =====
def is_weak_prompt(prompt: str) -> bool:
    norm = normalize_text(prompt)

    weak_prompt_patterns = [
        "谢谢", "对 谢谢", "好的", "好 的", "那就", "目前 我 只有 这些",
        "好 的", "对", "嗯", "收到", "那 就 等 你们 处理 喽"
    ]

    if compact_len(norm) < 6:
        return True

    if any(p in norm for p in weak_prompt_patterns):
        return True

    return False


def score_pair(prompt: str, chosen: str, rejected: str, context_mode: str, latest_user_query: str) -> float:
    score = 10.0

    if compact_len(prompt) < 4:
        score -= 2.0

    if compact_len(chosen) < 6:
        score -= 3.0

    if compact_len(rejected) < 2:
        score -= 1.0

    if context_mode == "multi_turn":
        score -= 0.5

    if is_low_information_reply(rejected):
        score += 1.0

    if is_question_like_response(rejected):
        score += 1.0

    if latest_user_query and is_semantically_misaligned(latest_user_query, chosen):
        score -= 3.0

    if latest_user_query and not is_semantically_misaligned(latest_user_query, rejected):
        score -= 0.5

    if difference_is_meaningful(chosen, rejected):
        score += 1.0
    else:
        score -= 2.0

    if is_weak_chosen(chosen):
        score -= 3.0

    if is_weak_prompt(prompt):
        score -= 2.0

    return max(0.0, round(score, 2))


def clean_pair(
    pos_sample: RawSample,
    neg_sample: RawSample,
    max_context_turns: int = 3,
    min_quality_score: float = 6.5
) -> PairResult:
    if pos_sample.utterances != neg_sample.utterances:
        return PairResult(keep=False, reason="drop_context_mismatch")

    utterances = [normalize_text(u) for u in pos_sample.utterances]
    chosen = normalize_text(pos_sample.response)
    rejected = normalize_text(neg_sample.response)
    context_text = " ".join(utterances)

    if contains_long_digit_seq(context_text) or contains_long_digit_seq(chosen) or contains_long_digit_seq(rejected):
        return PairResult(keep=False, reason="drop_long_digit_seq")

    if looks_like_url_or_id(context_text) or looks_like_url_or_id(chosen) or looks_like_url_or_id(rejected):
        return PairResult(keep=False, reason="drop_url_or_id")

    if digit_ratio(context_text) > 0.35 or digit_ratio(chosen) > 0.35 or digit_ratio(rejected) > 0.35:
        return PairResult(keep=False, reason="drop_high_digit_ratio")

    if contains_any_keyword(context_text, PROMO_KEYWORDS) or contains_any_keyword(chosen, PROMO_KEYWORDS) or contains_any_keyword(rejected, PROMO_KEYWORDS):
        return PairResult(keep=False, reason="drop_promo_related")

    if contains_any_keyword(context_text, PRODUCT_SPECIFIC_KEYWORDS) or contains_any_keyword(chosen, PRODUCT_SPECIFIC_KEYWORDS) or contains_any_keyword(rejected, PRODUCT_SPECIFIC_KEYWORDS):
        return PairResult(keep=False, reason="drop_product_specific")

    if is_low_information_reply(chosen):
        return PairResult(keep=False, reason="drop_low_info_chosen")

    # ===== 新增规则 1：chosen 不能太弱 =====
    if is_weak_chosen(chosen):
        return PairResult(keep=False, reason="drop_weak_chosen")

    prompt, context_mode, latest_user_query = choose_prompt(utterances, max_context_turns=max_context_turns)

    if not prompt or compact_len(prompt) <= 2:
        return PairResult(keep=False, reason="drop_weak_prompt")

    if context_mode == "single_turn" and is_low_information_user_text(prompt):
        return PairResult(keep=False, reason="drop_low_info_prompt")

    # ===== 新增规则 2：prompt 不能是尾巴句 =====
    if is_weak_prompt(prompt):
        return PairResult(keep=False, reason="drop_weak_prompt")

    # ===== 新增规则 3：multi-turn 最后一轮必须像个问题 =====
    if context_mode == "multi_turn" and not looks_like_complete_question(latest_user_query):
        return PairResult(keep=False, reason="drop_weak_multi_turn_tail")

    if latest_user_query and is_semantically_misaligned(latest_user_query, chosen):
        return PairResult(keep=False, reason="drop_semantic_mismatch_chosen")

    if chosen == rejected:
        return PairResult(keep=False, reason="drop_same_response")

    if not difference_is_meaningful(chosen, rejected):
        return PairResult(keep=False, reason="drop_weak_preference_gap")

    quality_score = score_pair(
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        context_mode=context_mode,
        latest_user_query=latest_user_query,
    )

    if quality_score < min_quality_score:
        return PairResult(keep=False, reason="drop_low_quality_score", quality_score=quality_score)

    return PairResult(
        keep=True,
        reason="keep",
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        context_mode=context_mode,
        quality_score=quality_score,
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
        "parsed_samples": 0,
        "paired_groups": 0,
        "kept": 0,
        "single_turn_kept": 0,
        "multi_turn_kept": 0,
    }

    raw_samples: List[RawSample] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            stats["total_lines"] += 1
            line = line.strip()
            if not line:
                continue

            sample = parse_tsv_line(line)
            if sample is None:
                stats["parse_failed"] = stats.get("parse_failed", 0) + 1
                continue

            raw_samples.append(sample)
            stats["parsed_samples"] += 1

    kept_records: List[Dict] = []

    for i in range(0, len(raw_samples) - 1, 2):
        s1 = raw_samples[i]
        s2 = raw_samples[i + 1]

        labels = {s1.label, s2.label}
        if labels != {0, 1}:
            stats["drop_invalid_pair_structure"] = stats.get("drop_invalid_pair_structure", 0) + 1
            continue

        pos_sample = s1 if s1.label == 1 else s2
        neg_sample = s2 if s1.label == 1 else s1

        stats["paired_groups"] += 1
        result = clean_pair(
            pos_sample=pos_sample,
            neg_sample=neg_sample,
            max_context_turns=max_context_turns,
            min_quality_score=min_quality_score,
        )

        if result.keep:
            kept_records.append({
                "prompt": result.prompt or "",
                "chosen": result.chosen or "",
                "rejected": result.rejected or "",
                "meta": {
                    "source": "ecd_open_data",
                    "context_mode": result.context_mode,
                    "quality_score": result.quality_score,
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

    print(f"[Done] total_lines={stats['total_lines']}, paired_groups={stats['paired_groups']}, kept={stats['kept']}")
    print(f"[Done] single_turn={stats['single_turn_kept']}, multi_turn={stats['multi_turn_kept']}")
    print(f"[Saved] cleaned DPO data -> {output_path}")
    print(f"[Saved] stats -> {stats_path}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean E-commerce Dialogue data for DPO.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to raw txt/tsv file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to cleaned DPO jsonl output.")
    parser.add_argument("--stats_path", type=str, required=True, help="Path to save stats json.")
    parser.add_argument("--max_context_turns", type=int, default=3, help="How many recent utterances to keep for multi-turn.")
    parser.add_argument("--min_quality_score", type=float, default=6.5, help="Minimum pair quality score to keep.")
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