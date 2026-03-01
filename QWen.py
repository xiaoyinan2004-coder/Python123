import os, json, time, re
import pandas as pd
import httpx
from openai import OpenAI

# ======================
# 配置（改这里）
# ======================
API_KEY = "sk-dc50719f7d2a4b38a908f7998fb391bf"  # 直接写在代码里（别提交到Git）
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

MODEL = "qwen-turbo"  # 或 qwen-plus / qwen-max

CSV_PATH  = "gold_label_test_labeled.csv"  # 你的dev/test csv
OUT_JSONL = "pred_qwen_test.jsonl"      # 输出jsonl

# ======================
# 你的 prompt（原样照搬）
# ======================
SYSTEM_PROMPT = """你是中文情感分析标注员。
重要：每次输入是一条“独立样本”。请清空并忽略任何历史对话、先前样本、外部知识推测的上下文。
你只能使用本次用户消息中提供的评论文本与标签规则作出判断。"""

USER_TEMPLATE = """
请对下面B站评论做情感分析，并输出严格json（只输出json，不要任何多余文字）。

【任务】
输出字段：
{{"polarity":"positive|negative|neutral|mixed","intensity":1,"confidence":0.0}}

【判定特殊规则】
反讽/阴阳怪气按真实情绪
雷姆/泪目是positive
 “666/牛逼/笑死”通常正向，但若语境明显嘲讽则负向
？？？多为负向/困惑；如果只是疑问信息可中性
判定为neutral时，若有感叹号、问号或带有一些情绪词（真，难道等等）则定为2
带有[笑哭]、[捂脸]、[doge]、颜文字表情包或[]中带有正向情绪时，大多判定为positive,但含有[笑哭]的语句中带有明显负面情绪(骂人)的判定为negative

【判定流程（必须按顺序）】
Step1：若评论主要是信息提问/打卡/操作陈述/无评价/纯复读台词 → polarity=neutral。
Step2：若同一条评论中同时包含明显正向与负向或出现“但/不过/然而/虽然…但是…”且两侧都有情绪 → polarity=mixed。
Step3：否则仅在 positive 与 negative 中选择更主要的一种。

polarity 四类：
positive：明确赞美/支持/喜欢/推荐/感动/认可制作（剪辑配乐信息量等）
negative：明确吐槽/不满/质疑/失望/厌恶/愤怒/攻击/反感广告带货
neutral：信息提问（BGM/集数/出处/时间点）、打卡前排、操作陈述（已收藏/三连/投币）、纯复读无评价
mixed：同一条中同时有明显正+负，常见结构如“但/不过/然而/虽然…但是…”

intensity 1-5：
1 极弱 语气平淡/轻微倾向（如“还行”“一般”“路过”）
2 较弱 有情绪但不强（如“不错”“有点尬”“不太喜欢”）
3 中等 明确表达情绪（如“很喜欢”“挺失望的”）
4 较强（有感叹号/重复/夸张词/情绪强烈/多重强调（如“太顶了！”“烦死了！”“离谱”））
5 极强（多重叹号或问号/辱骂/强烈号召/连续强化：拉完了/滚/垃圾/退钱/封了/举报）
mixed 的 intensity 取该评论中更强一侧的强度

现在请标注：
评论：<<<{comment}>>>
""".strip()



# ======================
# 客户端：强制超时，防卡住
# ======================
http_client = httpx.Client(timeout=httpx.Timeout(60.0, connect=20.0, read=60.0))
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, http_client=http_client)

# ======================
# 工具：抽取 JSON（避免模型多说话）
# ======================
def extract_json_obj(text: str):
    text = (text or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None

# 断点续跑：读取已完成 idx
def load_done_idxs(jsonl_path: str):
    done = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(int(rec.get("idx")))
            except Exception:
                pass
    return done

# 带重试（防网络抖动/限流）
def call_with_retry(messages, max_tries=6):
    last_err = None
    for t in range(1, max_tries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = str(e)
            sleep_s = min(2 ** (t - 1), 20)
            print(f"[retry {t}/{max_tries}] {last_err[:140]} ... sleep {sleep_s}s")
            time.sleep(sleep_s)
    raise RuntimeError(last_err)

# ======================
# 主流程
# ======================
df = pd.read_csv(CSV_PATH)
if "message" not in df.columns:
    raise ValueError("CSV 必须包含 message 列")
df["message"] = df["message"].fillna("").astype(str)

done = load_done_idxs(OUT_JSONL)
print(f"Loaded done idx count: {len(done)} (resume enabled)")

start = time.time()
with open(OUT_JSONL, "a", encoding="utf-8") as f:
    for i, row in df.iterrows():
        if int(i) in done:
            continue

        comment = row["message"]
        user_text = USER_TEMPLATE.format(comment=comment)

        # 1) 正常请求
        out = call_with_retry([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ])
        pred = extract_json_obj(out)

        # 2) 非JSON则纠错再来一次
        if pred is None:
            out2 = call_with_retry([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "user", "content": FIX_PROMPT},
            ])
            pred = extract_json_obj(out2)

        if pred is None:
            pred = {"parse_error": True, "raw": out[:200]}

        record = {
            "idx": int(i),
            "gold_polarity": str(row.get("polarity", "")).strip().lower(),
            "gold_intensity": str(row.get("intensity", "")).strip(),
            "pred": pred
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

        if (i + 1) % 10 == 0:
            print(f"[progress] {i+1}/{len(df)} elapsed={time.time()-start:.1f}s")

print("done:", OUT_JSONL)