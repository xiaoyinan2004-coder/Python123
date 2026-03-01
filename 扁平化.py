import json
import pandas as pd

# 输入文件：你上传的 jsonl（每行一个视频，里面包含 comments 列表）
in_path = "comments_hot_top20.jsonl"
out_path = "comments_flat.csv"

rows = []

with open(in_path, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            print(f"[WARN] 第 {line_no} 行不是合法 JSON，已跳过")
            continue

        # 兼容不同字段命名
        bvid = obj.get("bvid") or obj.get("BVID") or obj.get("video_id")
        aid = obj.get("aid") or obj.get("AID")
        title = obj.get("title") or obj.get("video_title")

        comments = obj.get("comments", [])
        if not isinstance(comments, list):
            continue

        for c in comments:
            if not isinstance(c, dict):
                continue

            rows.append({
                "bvid": bvid,
                "aid": aid,
                "title": title,
                "rpid": c.get("rpid") or c.get("id"),
                "ctime": c.get("ctime") or c.get("time"),
                "like": c.get("like") or c.get("likes"),
                "reply_count": c.get("reply_count") or c.get("rcount"),
                "message": c.get("message") or c.get("content") or c.get("text"),
            })

df = pd.DataFrame(rows)

# 可选：去掉完全空的 message
df["message"] = df["message"].astype(str).str.strip()
df = df[df["message"].ne("") & df["message"].ne("None")]

df.to_csv(out_path, index=False, encoding="utf-8-sig")
print("导出完成：", out_path)
print("总评论数：", len(df))
print(df.head(5))
