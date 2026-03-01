import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# 你的BV列表文件（你已上传的那份）
BV_LIST_PATH = Path("bilibili_popular_500_bvids.txt")

OUT_JSONL = Path("comments_hot_top20.jsonl")

VIEW_API = "https://api.bilibili.com/x/web-interface/view"
REPLY_API = "https://api.bilibili.com/x/v2/reply"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.bilibili.com",
}

# 如果你发现频繁 412/风控，可以把你浏览器的 Cookie（含 SESSDATA）贴进来
# 或者写到本地环境变量里再读：COOKIE = os.getenv("BILI_COOKIE", "")
COOKIE = "theme-tip-show=SHOWED; buvid_fp=9e26c3141bad51420fe72d3f2d89c226; _uuid=3F8497AA-431D-72B10-B413-1095B210EBF88E30283infoc; buvid3=532C55D3-7A3B-CD57-C53F-D3D2E5399BD632803infoc; b_nut=1767537232; rpdid=|(k))kmu|)u~0J'u~Y~lJ~kRR; theme-avatar-tip-show=SHOWED; DedeUserID=72602733; DedeUserID__ckMd5=abc8e965772f7bfb; hit-dyn-v2=1; CURRENT_QUALITY=64; buvid4=E160A863-31CB-5589-7786-6486C7B7A7BG56727-026020509-19sf+r2jsTSDjfCYXECKzQ%3D%3D; PVID=1; LIVE_BUVID=AUTO3517705388490639; ogv_device_support_hdr=0; bili_ticket=eyJhbGciOiJIUzI1NiIsImtpZCI6InMwMyIsInR5cCI6IkpXVCJ9.eyJleHAiOjE3NzEwNDEzMDcsImlhdCI6MTc3MDc4MjA0NywicGx0IjotMX0.qqR3guw4k_H7-QXd8I3OyB99eDZt-nmPQGS3NbDuN6g; bili_ticket_expires=1771041247; SESSDATA=cc0ea3c8%2C1786358362%2Cfbaf9%2A21CjBLx91LVc2TcBEm6eFT-EJG7yWWE0SBMI7wfCURhrf5SVCoXKZQJuIYlwZtm4gyyDcSVkpuVkZTYlozR2RsajFwVTlRVTBLcjdOZ0ZPLVZJSjZXMTN5VDVreDRxdUh0bHp0NzVkRzB6T1A5M1BEY2NPUS1VR2I0TWw2QWtLRjh0X3NTc1REWjN3IIEC; bili_jct=6d75ea2bcfee1856c7fe65eafab821e7; bp_t_offset_72602733=1168205824334495744; home_feed_column=4; browser_resolution=924-915; CURRENT_FNVAL=4048; sid=4olz473i; b_lsid=D6ABCBFA_19C561CB6D4"


def sleep_jitter(base: Tuple[float, float] = (0.6, 1.4)) -> None:
    time.sleep(random.uniform(*base))


def req_json(
    session: requests.Session,
    url: str,
    params: Dict[str, Any],
    max_retries: int = 4,
    timeout: int = 12,
) -> Dict[str, Any]:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            # 常见风控：412/429/403
            if resp.status_code in (412, 429, 403):
                # 退避
                backoff = 2.0 * attempt + random.random()
                time.sleep(backoff)
                continue

            resp.raise_for_status()
            data = resp.json()
            return data
        except Exception as e:
            last_err = e
            backoff = 1.2 * attempt + random.random()
            time.sleep(backoff)
    raise RuntimeError(f"Request failed after retries: {url} params={params} err={last_err}")


def bvids_from_file(path: Path) -> List[str]:
    bvids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        bv = line.strip()
        if bv:
            bvids.append(bv)
    return bvids


def get_aid(session: requests.Session, bvid: str) -> Optional[int]:
    data = req_json(session, VIEW_API, params={"bvid": bvid})
    if data.get("code") != 0:
        return None
    d = data.get("data") or {}
    aid = d.get("aid")
    return int(aid) if aid is not None else None


def fetch_hot_top20_comments(session: requests.Session, aid: int) -> List[Dict[str, Any]]:
    """
    抓取热门排序前20条一级评论：sort=2, ps=20, pn=1
    """
    params = {
        "type": 1,      # 1=视频评论
        "oid": aid,     # 对象ID：视频通常用 aid
        "pn": 1,
        "ps": 20,
        "sort": 2,      # 2=热度排序
    }
    data = req_json(session, REPLY_API, params=params)
    if data.get("code") != 0:
        return []

    d = data.get("data") or {}
    replies = d.get("replies") or []
    out: List[Dict[str, Any]] = []
    for r in replies[:20]:
        member = r.get("member") or {}
        content = r.get("content") or {}
        out.append(
            {
                "rpid": r.get("rpid"),
                "mid": r.get("mid"),
                "uname": member.get("uname"),
                "sex": member.get("sex"),
                "level": (member.get("level_info") or {}).get("current_level"),
                "like": r.get("like"),
                "ctime": r.get("ctime"),
                "message": content.get("message"),
                "reply_count": r.get("rcount") or r.get("count"),
            }
        )
    return out


def load_done_bvids(jsonl_path: Path) -> set:
    done = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                bv = obj.get("bvid")
                if bv:
                    done.add(bv)
            except Exception:
                continue
    return done


def main() -> None:
    bvids = bvids_from_file(BV_LIST_PATH)
    print(f"Loaded {len(bvids)} bvids from {BV_LIST_PATH}")

    done = load_done_bvids(OUT_JSONL)
    if done:
        print(f"Resume mode: {len(done)} already done in {OUT_JSONL}")

    session = requests.Session()
    session.headers.update(HEADERS)
    if COOKIE:
        session.headers["Cookie"] = COOKIE

    with OUT_JSONL.open("a", encoding="utf-8") as out:
        for idx, bvid in enumerate(bvids, 1):
            if bvid in done:
                continue

            try:
                aid = get_aid(session, bvid)
                sleep_jitter()

                if not aid:
                    record = {"bvid": bvid, "aid": None, "comments": [], "error": "no_aid"}
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    print(f"[{idx}/{len(bvids)}] {bvid} -> no aid")
                    continue

                comments = fetch_hot_top20_comments(session, aid)
                sleep_jitter()

                record = {"bvid": bvid, "aid": aid, "comments": comments, "error": None}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{idx}/{len(bvids)}] {bvid} aid={aid} comments={len(comments)}")

            except Exception as e:
                record = {"bvid": bvid, "aid": None, "comments": [], "error": str(e)}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{idx}/{len(bvids)}] {bvid} ERROR: {e}")

    print(f"Done. Output -> {OUT_JSONL.resolve()}")


if __name__ == "__main__":
    main()
