import json
import pandas as pd

in_jsonl = "pred_deepseek_test_.jsonl"   # 改成你的文件
out_xlsx = "pred_deepseek_test_.xlsx"

rows = []
with open(in_jsonl, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)

        pred = rec.get("pred", {}) if isinstance(rec.get("pred"), dict) else {}
        rows.append({
            "idx": rec.get("idx", ""),
            "message": rec.get("message", ""),
            "gold_polarity": rec.get("gold_polarity", ""),
            "gold_intensity": rec.get("gold_intensity", ""),
            "pred_polarity": pred.get("polarity", ""),
            "pred_intensity": pred.get("intensity", ""),
            "confidence": pred.get("confidence", ""),
            "parse_error": pred.get("parse_error", False),
            "raw_pred": pred.get("raw", "")
        })

df = pd.DataFrame(rows)
df.to_excel(out_xlsx, index=False)
print("saved:", out_xlsx)
