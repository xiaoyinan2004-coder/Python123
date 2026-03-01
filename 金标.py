import math
import pandas as pd
import numpy as np

# =========================
# 配置
# =========================
in_path = "comments_clean.csv"

# 你想标注的总量（建议 800~1000）
TOTAL_N = 1000

# 划分（按“视频维度”切分，避免同一视频同时进 dev/test）
DEV_RATIO = 0.2   # 20% 视频进 dev，其余进 test
RANDOM_SEED = 42

# 输出
#out_gold_all_csv  = "gold_label_all.csv"
#out_gold_dev_csv  = "gold_label_dev.csv"
#out_gold_test_csv = "gold_label_test.csv"

# 如果你想要 Excel（更适合人工标注），取消注释：
out_gold_all_xlsx  = "gold_label_all.xlsx"
out_gold_dev_xlsx  = "gold_label_dev.xlsx"
out_gold_test_xlsx = "gold_label_test.xlsx"


# =========================
# 读取数据
# =========================
df = pd.read_csv(in_path)
if "message" not in df.columns:
    raise ValueError("缺少 message 列，请检查 comments_clean.csv")

# 选择“视频ID列”（优先 bvid）
video_col = "bvid" if "bvid" in df.columns else ("aid" if "aid" in df.columns else None)
if video_col is None:
    raise ValueError("找不到 bvid/aid 列。为保证按视频切分，请在扁平化时保留 bvid 或 aid。")

# 去掉空文本（保险）
df["message"] = df["message"].fillna("").astype(str).str.strip()
df = df[df["message"].ne("")].copy()

# =========================
# 1) 按视频分层抽样：总量 TOTAL_N
# =========================
rng = np.random.default_rng(RANDOM_SEED)

# 每个视频的评论数
counts = df.groupby(video_col).size().rename("n")
videos = counts.index.to_list()

# 如果总量超过现有数据，直接取全量
TOTAL_N = min(TOTAL_N, len(df))

# 按比例分配每个视频抽样数（至少1条；但如果视频太多，可能超过TOTAL_N，需要回收）
alloc = (counts / counts.sum() * TOTAL_N).apply(math.floor).astype(int)

# 保证至少 1 条（如果视频数 <= TOTAL_N）
if len(videos) <= TOTAL_N:
    alloc[alloc < 1] = 1

# 调整分配，使 sum(alloc)=TOTAL_N
def adjust_alloc(alloc_series, target):
    alloc_series = alloc_series.copy()
    cur = int(alloc_series.sum())

    # 若超了，按“分配最多的视频”逐个减（但不能减到0，如果视频数<=target）
    while cur > target:
        idx = alloc_series.sort_values(ascending=False).index[0]
        if len(alloc_series) <= target:
            if alloc_series.loc[idx] > 1:
                alloc_series.loc[idx] -= 1
                cur -= 1
            else:
                # 找到下一个可减的
                candidates = alloc_series[alloc_series > 1].sort_values(ascending=False)
                if candidates.empty:
                    break
                idx = candidates.index[0]
                alloc_series.loc[idx] -= 1
                cur -= 1
        else:
            # 视频数>target，则允许减到0
            alloc_series.loc[idx] -= 1
            cur -= 1

    # 若少了，按“剩余最多的视频”逐个加
    # 但不能超过该视频总数
    while cur < target:
        remaining = counts - alloc_series
        idx = remaining.sort_values(ascending=False).index[0]
        if remaining.loc[idx] <= 0:
            break
        alloc_series.loc[idx] += 1
        cur += 1

    return alloc_series

alloc = adjust_alloc(alloc, TOTAL_N)

# 执行抽样
sampled_parts = []
for vid, k in alloc.items():
    if k <= 0:
        continue
    part = df[df[video_col] == vid]
    k = min(int(k), len(part))
    sampled_parts.append(part.sample(n=k, random_state=int(rng.integers(0, 1_000_000_000))))

gold = pd.concat(sampled_parts, ignore_index=True)

# =========================
# 2) 按“视频维度”切分 dev/test
# =========================
unique_videos = gold[video_col].dropna().unique().tolist()
rng.shuffle(unique_videos)

dev_video_n = max(1, int(len(unique_videos) * DEV_RATIO))
dev_videos = set(unique_videos[:dev_video_n])

gold["split"] = gold[video_col].apply(lambda x: "dev" if x in dev_videos else "test")

gold_dev = gold[gold["split"] == "dev"].copy()
gold_test = gold[gold["split"] == "test"].copy()

# =========================
# 3) 加入待标注列（任务A：polarity + intensity）
# =========================
# 你后续也可以加 emotion / confidence 等列
for d in (gold, gold_dev, gold_test):
    d["polarity"] = ""     # positive / neutral / negative / mixed
    d["intensity"] = ""    # 1-5
    d["annotator"] = ""    # 标注人（可选）
    d["note"] = ""         # 备注（可选）

# 建议输出列顺序：关键信息在前
front_cols = [c for c in [video_col, "rpid", "ctime", "like", "reply_count", "message", "split",
                          "polarity", "intensity", "annotator", "note"] if c in gold.columns]
other_cols = [c for c in gold.columns if c not in front_cols]
gold = gold[front_cols + other_cols]
gold_dev = gold_dev[front_cols + [c for c in gold_dev.columns if c not in front_cols]]
gold_test = gold_test[front_cols + [c for c in gold_test.columns if c not in front_cols]]

# =========================
# 4) 导出
# =========================
#gold.to_csv(out_gold_all_csv, index=False, encoding="utf-8-sig")
#gold_dev.to_csv(out_gold_dev_csv, index=False, encoding="utf-8-sig")
#gold_test.to_csv(out_gold_test_csv, index=False, encoding="utf-8-sig")

# 如需 Excel（更适合人工标注），取消注释：
gold.to_excel(out_gold_all_xlsx, index=False)
gold_dev.to_excel(out_gold_dev_xlsx, index=False)
gold_test.to_excel(out_gold_test_xlsx, index=False)

print("抽样与切分完成！")
print(f"总金标集: {len(gold)}  | dev: {len(gold_dev)}  | test: {len(gold_test)}")
print("输出：")
print(" -", out_gold_all_csv)
print(" -", out_gold_dev_csv)
print(" -", out_gold_test_csv)
