import json
import pandas as pd

IN_JSONL = "pred_deepseek_dev_v2.jsonl"
OUT_CSV  = "dev_v2_mismatches.csv"

rows = []
total = 0
wrong = 0
parse_err = 0

def norm_pol(x):
    if x is None: return ""
    return str(x).strip().lower()

def norm_int(x):
    if x is None: return ""
    s = str(x).strip()
    # 兼容 "3.0" / 3 / "3"
    try:
        return str(int(float(s)))
    except:
        return s

with open(IN_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        total += 1
        rec = json.loads(line)

        msg = rec.get("message", "")
        gold_pol = norm_pol(rec.get("gold_polarity"))
        gold_int = norm_int(rec.get("gold_intensity"))

        pred = rec.get("pred", {}) if isinstance(rec.get("pred"), dict) else {}
        if pred.get("parse_error") or "raw" in pred:
            parse_err += 1
            rows.append({
                "idx": rec.get("idx", ""),
                "message": msg,
                "gold_polarity": gold_pol,
                "gold_intensity": gold_int,
                "pred_polarity": "",
                "pred_intensity": "",
                "error_type": "parse_error",
                "raw_pred": str(pred)[:300]
            })
            continue

        pred_pol = norm_pol(pred.get("polarity"))
        pred_int = norm_int(pred.get("intensity"))
        conf = pred.get("confidence", "")

        pol_ok = (pred_pol == gold_pol) if gold_pol else True
        int_ok = (pred_int == gold_int) if gold_int else True

        if (not pol_ok) or (not int_ok):
            wrong += 1
            rows.append({
                "idx": rec.get("idx", ""),
                "message": msg,
                "gold_polarity": gold_pol,
                "pred_polarity": pred_pol,
                "gold_intensity": gold_int,
                "pred_intensity": pred_int,
                "confidence": conf,
                "error_type": ("polarity_wrong" if (not pol_ok) else "") + ("|intensity_wrong" if (not int_ok) else ""),
            })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("Done.")
print("total:", total, "wrong:", wrong, "parse_err:", parse_err)
print("Saved:", OUT_CSV)
print(df.head(10))
