import os
import re
import math
import pandas as pd
import matplotlib.pyplot as plt

# =====================
# 配置
# =====================
in_path = "comments_clean.csv"
out_dir = "eda_figs"
report_path = "eda_report.md"
os.makedirs(out_dir, exist_ok=True)

# =====================
# 读取
# =====================
df = pd.read_csv(in_path)

# 兼容字段
if "message" not in df.columns:
    raise ValueError("找不到 message 列，请检查 comments_clean.csv")

# 缺失修正
df["message"] = df["message"].fillna("").astype(str)

# =====================
# 基本统计特征
# =====================
df["char_len"] = df["message"].str.len()

# 统计“有效字符”（中文/字母/数字）
valid_pat = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
df["valid_char_cnt"] = df["message"].apply(lambda s: len(valid_pat.findall(s)))
df["valid_ratio"] = df.apply(lambda r: (r["valid_char_cnt"] / r["char_len"]) if r["char_len"] > 0 else 0.0, axis=1)

# 数值列转 numeric
for col in ["like", "reply_count", "ctime"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# 视频数量与每视频评论数（如果有 bvid/aid）
video_col = None
if "bvid" in df.columns:
    video_col = "bvid"
elif "aid" in df.columns:
    video_col = "aid"

video_cnt = df[video_col].nunique() if video_col else None
per_video_counts = df.groupby(video_col).size() if video_col else None

# =====================
# 图 1：评论长度分布
# =====================
plt.figure()
plt.hist(df["char_len"], bins=50)
plt.title("Comment Length Distribution (char_len)")
plt.xlabel("char_len")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "length_hist.png"), dpi=200)
plt.close()

# 图 2：超短评论占比（不同阈值）
thresholds = [5, 10, 20]
short_rates = {t: (df["char_len"] < t).mean() for t in thresholds}

plt.figure()
plt.bar([str(t) for t in thresholds], [short_rates[t] for t in thresholds])
plt.title("Short Comment Rate")
plt.xlabel("threshold (char_len < t)")
plt.ylabel("rate")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "short_rate.png"), dpi=200)
plt.close()

# 图 3：有效字符比例分布
plt.figure()
plt.hist(df["valid_ratio"], bins=50)
plt.title("Valid Character Ratio Distribution")
plt.xlabel("valid_ratio")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "valid_ratio_hist.png"), dpi=200)
plt.close()

# 图 4：like 分布（log1p）
if "like" in df.columns:
    like_log = df["like"].fillna(0).clip(lower=0).apply(lambda x: math.log1p(x))
    plt.figure()
    plt.hist(like_log, bins=50)
    plt.title("Like Distribution (log1p)")
    plt.xlabel("log(1+like)")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "like_log_hist.png"), dpi=200)
    plt.close()

# 图 5：reply_count 分布（log1p）
if "reply_count" in df.columns:
    rp_log = df["reply_count"].fillna(0).clip(lower=0).apply(lambda x: math.log1p(x))
    plt.figure()
    plt.hist(rp_log, bins=50)
    plt.title("Reply Count Distribution (log1p)")
    plt.xlabel("log(1+reply_count)")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reply_log_hist.png"), dpi=200)
    plt.close()

# 图 6：每视频评论数分布（检查是否都是 20 条）
if per_video_counts is not None:
    plt.figure()
    plt.hist(per_video_counts.values, bins=30)
    plt.title("Comments per Video Distribution")
    plt.xlabel("comments per video")
    plt.ylabel("video count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "per_video_counts.png"), dpi=200)
    plt.close()

# =====================
# 典型样本输出（论文展示用）
# =====================
def top_samples(col, n=10):
    if col not in df.columns:
        return pd.DataFrame()
    tmp = df.sort_values(col, ascending=False).head(n)
    keep_cols = [c for c in [video_col, "rpid", "ctime", "like", "reply_count", "char_len", "message"] if c and c in df.columns]
    return tmp[keep_cols]

top_like = top_samples("like", 10)
top_reply = top_samples("reply_count", 10)
top_long = df.sort_values("char_len", ascending=False).head(10)[[c for c in [video_col, "rpid", "like", "reply_count", "char_len", "message"] if c and c in df.columns]]

# =====================
# 生成 Markdown 报告
# =====================
lines = []
lines.append("# EDA Report: Bilibili Comments\n")

lines.append("## 1. Basic Stats\n")
lines.append(f"- Total comments: **{len(df)}**\n")
if video_cnt is not None:
    lines.append(f"- Total videos ({video_col}): **{video_cnt}**\n")
lines.append("\n")

lines.append("## 2. Missing Values\n")
missing = df.isna().mean().sort_values(ascending=False)
lines.append(missing.to_frame("missing_rate").to_markdown())
lines.append("\n\n")

lines.append("## 3. Length & Text Quality\n")
desc_len = df["char_len"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).to_frame("char_len")
lines.append(desc_len.to_markdown())
lines.append("\n\n")
lines.append("- Short comment rate:\n")
for t in thresholds:
    lines.append(f"  - char_len < {t}: **{short_rates[t]:.2%}**\n")
lines.append("\n")

lines.append("## 4. Popularity Distribution\n")
if "like" in df.columns:
    lines.append(df["like"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_frame("like").to_markdown())
    lines.append("\n\n")
if "reply_count" in df.columns:
    lines.append(df["reply_count"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_frame("reply_count").to_markdown())
    lines.append("\n\n")

if per_video_counts is not None:
    lines.append("## 5. Comments per Video\n")
    lines.append(per_video_counts.describe().to_frame("comments_per_video").to_markdown())
    lines.append("\n\n")

lines.append("## 6. Figures\n")
for fn in ["length_hist.png", "short_rate.png", "valid_ratio_hist.png", "like_log_hist.png", "reply_log_hist.png", "per_video_counts.png"]:
    p = os.path.join(out_dir, fn)
    if os.path.exists(p):
        lines.append(f"![]({p})\n")

lines.append("\n## 7. Top Samples\n")
if not top_like.empty:
    lines.append("### Top-10 by like\n")
    lines.append(top_like.to_markdown(index=False))
    lines.append("\n\n")
if not top_reply.empty:
    lines.append("### Top-10 by reply_count\n")
    lines.append(top_reply.to_markdown(index=False))
    lines.append("\n\n")

lines.append("### Top-10 longest comments\n")
lines.append(top_long.to_markdown(index=False))
lines.append("\n")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("EDA 完成！")
print("图表目录：", out_dir)
print("报告文件：", report_path)
