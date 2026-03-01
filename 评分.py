import os
import json
from collections import Counter
import pandas as pd

# ========= 配置（方式A：手动列出文件）=========
PRED_FILES = [
    "pred_deepseek_test.jsonl",
    "pred_doubao_test.jsonl",
    "pred_qwen_test.jsonl",
]

OUT_CSV = "model_compare_dev234.csv"

VALID_POLARITY = ["positive", "negative", "neutral", "mixed"]
POL_SET = set(VALID_POLARITY)

POL_MAP = {
    "pos": "positive", "positive": "positive", "正向": "positive", "积极": "positive", "+": "positive",
    "neg": "negative", "negative": "negative", "负向": "negative", "消极": "negative", "-": "negative",
    "neu": "neutral",  "neutral": "neutral",  "中性": "neutral", "客观": "neutral", "0": "neutral",
    "mix": "mixed",    "mixed": "mixed",      "混合": "mixed", "正负": "mixed"
}

def norm_polarity(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    s = "".join(s.split())
    s = POL_MAP.get(s, s)
    return s if s in POL_SET else None

def norm_intensity(x):
    if x is None:
        return None
    s = str(x).strip()

    # 处理范围：3-4 / 3—4 / 3~4 -> 取更强（4）
    for sep in ["-", "—", "~"]:
        if sep in s:
            parts = [p.strip() for p in s.split(sep) if p.strip()]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                v = max(int(parts[0]), int(parts[1]))
                return v if 1 <= v <= 5 else None

    # 中文数字
    cn = {"一":1,"二":2,"三":3,"四":4,"五":5}
    if s in cn:
        return cn[s]

    # 浮点/字符串数字
    try:
        v = int(float(s))
        return v if 1 <= v <= 5 else None
    except:
        return None

def safe_get_pred(record):
    pred = record.get("pred")
    return pred if isinstance(pred, dict) else {}

def macro_f1(tp, fp, fn, labels):
    f1s = []
    for lab in labels:
        _tp = tp.get(lab, 0)
        _fp = fp.get(lab, 0)
        _fn = fn.get(lab, 0)
        prec = _tp / (_tp + _fp) if (_tp + _fp) > 0 else 0.0
        rec  = _tp / (_tp + _fn) if (_tp + _fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0

def score_one(jsonl_path: str):
    total = 0
    parse_ok = 0

    # polarity
    correct = 0
    valid_gold = 0
    tp = Counter(); fp = Counter(); fn = Counter()

    # intensity
    abs_err_sum = 0.0
    abs_err_n = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            rec = json.loads(line)

            pred_obj = safe_get_pred(rec)
            # parse_ok：若 pred 里带 parse_error 或 raw 视为失败
            if pred_obj and not pred_obj.get("parse_error", False) and "raw" not in pred_obj:
                parse_ok += 1

            gold_pol = norm_polarity(rec.get("gold_polarity"))
            gold_int = norm_intensity(rec.get("gold_intensity"))

            pred_pol = norm_polarity(pred_obj.get("polarity"))
            pred_int = norm_intensity(pred_obj.get("intensity"))

            # polarity
            if gold_pol is not None:
                valid_gold += 1
                if pred_pol is None:
                    fn[gold_pol] += 1
                else:
                    if pred_pol == gold_pol:
                        correct += 1
                        tp[gold_pol] += 1
                    else:
                        fp[pred_pol] += 1
                        fn[gold_pol] += 1

            # intensity
            if gold_int is not None and pred_int is not None:
                abs_err_sum += abs(pred_int - gold_int)
                abs_err_n += 1

    json_rate = parse_ok / total if total else 0.0
    acc = correct / valid_gold if valid_gold else 0.0
    mf1 = macro_f1(tp, fp, fn, VALID_POLARITY) if valid_gold else 0.0
    mae = abs_err_sum / abs_err_n if abs_err_n else None

    return {
        "file": os.path.basename(jsonl_path),
        "path": jsonl_path,
        "total": total,
        "json_parse_rate": round(json_rate, 6),
        "polarity_acc": round(acc, 6),
        "polarity_macro_f1": round(mf1, 6),
        "intensity_mae": (round(mae, 6) if mae is not None else ""),
        "intensity_scored_n": abs_err_n,
        "valid_gold_polarity_n": valid_gold,
    }

# ========= 文件存在性检查 =========
for p in PRED_FILES:
    if not os.path.exists(p):
        raise FileNotFoundError(f"文件不存在：{p}")

# ========= 评分汇总 =========
rows = [score_one(p) for p in PRED_FILES]
df = pd.DataFrame(rows)

# 按 Macro-F1、JSON解析率排序
df = df.sort_values(by=["polarity_macro_f1", "json_parse_rate"], ascending=[False, False])

df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print("已生成对比表：", OUT_CSV)
print(df[["file","json_parse_rate","polarity_acc","polarity_macro_f1","intensity_mae","intensity_scored_n"]].to_string(index=False))
