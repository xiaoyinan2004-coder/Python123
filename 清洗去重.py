import re
import pandas as pd

# ====== 输入/输出 ======
in_path = "comments_flat.csv"
out_path = "comments_clean.csv"
report_path = "clean_report.txt"

# ====== 读取 ======
df = pd.read_csv(in_path)

# 统一列名（如果你之前字段不一致也能跑）
col_map = {
    "content": "message",
    "text": "message",
    "likes": "like",
    "rcount": "reply_count",
}
for k, v in col_map.items():
    if k in df.columns and v not in df.columns:
        df[v] = df[k]

need_cols = ["message"]
for c in need_cols:
    if c not in df.columns:
        raise ValueError(f"缺少必要列：{c}，请检查 comments_flat.csv 的列名")

# ====== 基础清洗：message 规范化 ======
def normalize_text(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = s.replace("\u3000", " ")          # 全角空格
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()    # 连续空白合并
    # 去掉零宽字符
    s = s.replace("\u200b", "").replace("\ufeff", "")
    return s

df["message"] = df["message"].apply(normalize_text)

# ====== 过滤规则（可按论文写进“数据预处理”） ======
# 1) 去空
mask_nonempty = df["message"].str.len() > 0

# 2) 去“几乎全是标点/表情/符号”的内容：要求至少含 2 个中文/字母/数字
valid_char_pat = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
def count_valid_chars(s: str) -> int:
    return len(valid_char_pat.findall(s))

df["valid_char_cnt"] = df["message"].apply(count_valid_chars)
mask_valid = df["valid_char_cnt"] >= 2

# 3) 去超短（可选）：长度 < 3 的过滤
mask_len = df["message"].str.len() >= 3

before_n = len(df)
df = df[mask_nonempty & mask_valid & mask_len].copy()
after_filter_n = len(df)

# ====== 去重 ======
# 优先按 rpid 去重（如果存在）
before_dedup_n = len(df)
if "rpid" in df.columns:
    df = df.drop_duplicates(subset=["rpid"], keep="first")

# 再按 message 去重（复制粘贴刷屏）
df = df.drop_duplicates(subset=["message"], keep="first")
after_dedup_n = len(df)

# ====== 类型修正（可选） ======
for col in ["like", "reply_count", "ctime"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ====== 输出 ======
# 删除中间列
df = df.drop(columns=["valid_char_cnt"], errors="ignore")

df.to_csv(out_path, index=False, encoding="utf-8-sig")

# ====== 生成简单清洗报告（论文可用） ======
report_lines = []
report_lines.append(f"Input rows: {before_n}")
report_lines.append(f"After filtering (nonempty + valid chars>=2 + len>=3): {after_filter_n}")
report_lines.append(f"Before dedup: {before_dedup_n}")
report_lines.append(f"After dedup (rpid then message): {after_dedup_n}")
report_lines.append("")
report_lines.append("Column summary:")
report_lines.append(", ".join(df.columns.tolist()))

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print("清洗完成！")
print("输出文件：", out_path)
print("报告文件：", report_path)
print("清洗后条数：", len(df))
print(df.head(5))
