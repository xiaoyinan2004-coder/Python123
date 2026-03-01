import os, json
import pandas as pd
from openai import OpenAI

DEV_PATH = "gold_label_test_labeled.csv"
OUT_JSONL = "pred_deepseek_test.jsonl"

client = OpenAI(
    ##api_key=os.environ["DEEPSEEK_API_KEY"],
    api_key="sk-bdd0dc7f233e4d4182bc302279152044",
    base_url="https://api.deepseek.com"
)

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







df = pd.read_csv(DEV_PATH)

with open(OUT_JSONL, "w", encoding="utf-8") as f:
    for i, row in df.iterrows():
        comment = str(row["message"])
        user_prompt = USER_TEMPLATE.format(comment=comment)

        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},  # DeepSeek JSON Output :contentReference[oaicite:3]{index=3}
        )

        content = resp.choices[0].message.content or ""
        # content 理论上是 JSON 字符串，但仍建议做一次解析校验
        try:
            pred = json.loads(content)
        except Exception:
            pred = {"parse_error": True, "raw": content}

        record = {
            "idx": int(i),
            "message": comment,
            "gold_polarity": str(row.get("polarity", "")).strip().lower(),
            "gold_intensity": str(row.get("intensity", "")).strip(),
            "pred": pred
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("saved:", OUT_JSONL)
