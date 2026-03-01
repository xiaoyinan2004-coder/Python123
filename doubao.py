import os, json, time, re
import pandas as pd
from openai import OpenAI

# ======================
# 配置
# ======================
CSV_PATH  = "gold_label_test_labeled.csv"   # 改成你的 test 或 dev
OUT_JSONL = "pred_doubao_test.jsonl"     # 输出文件

MODEL = "doubao-seed-2-0-mini-260215"
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

API_KEY = "13c17320-5eaa-4565-b04b-be8719d9123d"

if not API_KEY:
    raise RuntimeError("未找到 ARK_API_KEY，请先 export ARK_API_KEY=你的key")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60)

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

【示例】（学习格式与口径）
下面示例仅用于学习标签口径与输出格式；除示例外，不得引入任何其他上下文。
输入：<<<二相乐园这就结束了吗。火花花，爻老板，姬子，狼尊…太多遗憾，太多离别，为什么，谁能想到我们一开始还想着这一定是个欢愉又轻松的故事。>>> 
输出：{{"polarity":"mixed","intensity":3,"confidence":0.8}}

输入：<<<这怎么整的像弓箭手大作战一样[热][热]>>> 
输出：{{"polarity":"neutral","intensity":2,"confidence":0.8}}

输入：<< [胜利][脸红]>>> 
输出：{{"polarity":"neutral","intensity":1,"confidence":0.8}}

输入：<<<妖族果然是最好用的炼器材料啊>>> 
输出：{{"polarity":"positive","intensity":4,"confidence":0.8}}

输入：<<<up你走了 我们吃什么啊>>> 
输出：{{"polarity":"neutral","intensity":3,"confidence":0.8}}

现在请标注：
评论：<<<{comment}>>>
""".strip()


FIX_PROMPT = """你的输出不是严格JSON对象。
请只输出一个JSON对象（不要解释/不要markdown/不要代码块）：
{"polarity":"positive|negative|neutral|mixed","intensity":1,"confidence":0.0}
"""

# ======================
# 工具：抽取 JSON
# ======================
def extract_json_obj(text: str):
    text = (text or "").strip()
    if not text:
        return None
    # 直接整体解析
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 抓取第一个 {...}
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

def get_done_idxs(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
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

def call_responses_with_retry(input_payload, max_tries=5):
    last_err = None
    for t in range(1, max_tries + 1):
        try:
            resp = client.responses.create(
                model=MODEL,
                input=input_payload,
            )
            # Responses API: 返回里通常是 output_text
            text = getattr(resp, "output_text", None)
            if text is None:
                # 兜底：尝试从 dict 里找
                d = resp.model_dump() if hasattr(resp, "model_dump") else {}
                text = d.get("output_text", "")
            return text or ""
        except Exception as e:
            last_err = str(e)
            sleep_s = min(2 ** (t - 1), 20)
            print(f"[retry {t}/{max_tries}] {last_err[:120]} ... sleep {sleep_s}s")
            time.sleep(sleep_s)
    raise RuntimeError(last_err)

# ======================
# 读取 CSV
# ======================
df = pd.read_csv(CSV_PATH)
if "message" not in df.columns:
    raise ValueError("CSV 必须包含 message 列")
df["message"] = df["message"].fillna("").astype(str)

done = get_done_idxs(OUT_JSONL)
print(f"Loaded done idx count: {len(done)} (resume enabled)")

# ======================
# 批量推理
# ======================
start = time.time()
with open(OUT_JSONL, "a", encoding="utf-8") as f:
    for i, row in df.iterrows():
        if int(i) in done:
            continue

        comment = row["message"]
        user_text = USER_TEMPLATE.format(comment=comment)

        # 第一次请求
        input_payload = [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": SYSTEM_PROMPT + "\n\n" + user_text}
            ]
        }]

        pred = None
        err = None

        try:
            out = call_responses_with_retry(input_payload)
            pred = extract_json_obj(out)
            if pred is None:
                # 第二次：纠错请求
                input_payload_fix = [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": SYSTEM_PROMPT + "\n\n" + user_text + "\n\n" + FIX_PROMPT}
                    ]
                }]
                out2 = call_responses_with_retry(input_payload_fix)
                pred = extract_json_obj(out2)
                if pred is None:
                    err = f"non_json_output: {out[:200]}"
        except Exception as e:
            err = str(e)

        if pred is None:
            pred = {"parse_error": True, "error": err}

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