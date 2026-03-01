import time
import random
import requests

POPULAR_API = "https://api.bilibili.com/x/web-interface/popular"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json, text/plain, */*",
}

def fetch_popular_bvids(target_count=200, sleep_range=(0.4, 1.2)):
    """
    获取B站“综合热门”列表的BV号，默认拿200个。
    """
    session = requests.Session()
    session.headers.update(HEADERS)

    bvids = []
    seen = set()
    page = 1
    page_size = 50  # 该接口常见每页返回约50条，具体以实际返回为准

    while len(bvids) < target_count:
        params = {"pn": page, "ps": page_size}
        resp = session.get(POPULAR_API, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != 0:
            raise RuntimeError(f"API返回异常: code={data.get('code')}, message={data.get('message')}")

        items = (data.get("data") or {}).get("list") or []
        if not items:
            break

        for it in items:
            bvid = it.get("bvid")
            if bvid and bvid not in seen:
                seen.add(bvid)
                bvids.append(bvid)
                if len(bvids) >= target_count:
                    break

        page += 1
        time.sleep(random.uniform(*sleep_range))  # 轻微限速，降低风控概率

    return bvids

if __name__ == "__main__":
    bvids = fetch_popular_bvids(500)
    print(f"共获取到 {len(bvids)} 个BV号：")
    for i, bv in enumerate(bvids, 1):
        print(f"{i:03d}\t{bv}")

    # 如需保存到文件：
    with open("bilibili_popular_500_bvids.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(bvids))
    print("已写入 bilibili_popular_500_bvids.txt")
