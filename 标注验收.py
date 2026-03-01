import pandas as pd

# ====== 1) 改这里：你的 dev 标注 CSV 路径 ======
in_csv = "gold_label_dev_labeled.csv"   # 例如：/mnt/data/gold_label_dev.csv

# ====== 2) 输出验收报告（txt）路径 ======
out_txt = "dev_label_check_report.txt"

df = pd.read_csv(in_csv)

# ====== 3) 必要列检查 ======
need_cols = ["message", "polarity", "intensity"]
missing = [c for c in need_cols if c not in df.columns]
if missing:
    raise ValueError(f"缺少列：{missing}。请确认CSV表头包含 message/polarity/intensity")

# ====== 4) 规范化 ======
valid_polarity = {"positive", "negative", "neutral", "mixed"}
valid_intensity = {"1", "2", "3", "4", "5"}

df["message"] = df["message"].fillna("").astype(str)
df["polarity"] = df["polarity"].fillna("").astype(str).str.strip().str.lower()
df["intensity"] = df["intensity"].fillna("").astype(str).str.strip()

# ====== 5) 检查空值 / 非法 ======
empty_pol = df[df["polarity"] == ""]
empty_int = df[df["intensity"] == ""]

bad_pol = df[(df["polarity"] != "") & (~df["polarity"].isin(valid_polarity))]
bad_int = df[(df["intensity"] != "") & (~df["intensity"].isin(valid_intensity))]

# 分布统计
pol_dist = df["polarity"].value_counts(dropna=False)
int_dist = df["intensity"].value_counts(dropna=False).sort_index()

# ====== 6) 生成报告 ======
lines = []
lines.append("=== DEV 标注验收报告（CSV）===")
lines.append(f"输入文件: {in_csv}")
lines.append(f"总行数: {len(df)}")
lines.append("")

lines.append("【空值统计】")
lines.append(f"polarity 空值数: {len(empty_pol)}")
lines.append(f"intensity 空值数: {len(empty_int)}")
lines.append("")

lines.append("【非法值统计】")
lines.append(f"polarity 非法值数: {len(bad_pol)}")
lines.append(f"intensity 非法值数: {len(bad_int)}")
lines.append("")

lines.append("【polarity 分布】")
lines.append(pol_dist.to_string())
lines.append("")

lines.append("【intensity 分布】")
lines.append(int_dist.to_string())
lines.append("")

# 附异常样例（前N条）
N = 20
if len(bad_pol) > 0:
    lines.append(f"【polarity 非法样例（前{min(N, len(bad_pol))}条）】")
    lines.append(bad_pol[["message", "polarity"]].head(N).to_string(index=False))
    lines.append("")

if len(bad_int) > 0:
    lines.append(f"【intensity 非法样例（前{min(N, len(bad_int))}条）】")
    lines.append(bad_int[["message", "intensity"]].head(N).to_string(index=False))
    lines.append("")

if len(empty_pol) > 0:
    lines.append(f"【polarity 空值样例（前{min(N, len(empty_pol))}条）】")
    lines.append(empty_pol[["message"]].head(N).to_string(index=False))
    lines.append("")

if len(empty_int) > 0:
    lines.append(f"【intensity 空值样例（前{min(N, len(empty_int))}条）】")
    lines.append(empty_int[["message"]].head(N).to_string(index=False))
    lines.append("")

with open(out_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("验收完成！报告已保存：", out_txt)
print("摘要：")
print(f"- 总行数: {len(df)}")
print(f"- polarity 空值: {len(empty_pol)} | 非法: {len(bad_pol)}")
print(f"- intensity 空值: {len(empty_int)} | 非法: {len(bad_int)}")
