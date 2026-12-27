"""Opt-in paid evaluation. Synthetic examples only, one request per case."""
import asyncio
import json
from pathlib import Path
from time import monotonic

from Sources.application.context import QueryRewriter
from Sources.application.settings import load_settings

BASE = "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"
SPEED = "Xe máy chạy quá tốc độ 15 km/h bị phạt bao nhiêu?"
CASES = [
    (BASE, "Còn xe máy thì sao?", "xe máy|đèn đỏ|phạt", "ô tô"),
    (BASE, "Có bị trừ điểm không?", "ô tô|đèn đỏ|điểm", ""),
    (BASE, "Nếu gây tai nạn thì sao?", "ô tô|đèn đỏ|tai nạn", ""),
    (BASE, "Năm 2023 thì sao?", "2023|ô tô|đèn đỏ", ""),
    (BASE, "Còn vượt đèn vàng?", "ô tô|đèn vàng", "đèn đỏ"),
    (BASE, "Thế còn xe tải?", "xe tải|đèn đỏ", "ô tô"),
    (SPEED, "À tôi nhầm, là 25 km/h.", "25|xe máy|tốc độ", "15"),
    (SPEED, "Tôi đi ô tô chứ không phải xe máy.", "ô tô|15|tốc độ", "xe máy"),
    (SPEED, "Nếu chỉ quá 5 km/h?", "5|xe máy|tốc độ", "15"),
    (SPEED, "Nếu xảy ra ngày 01/01/2025?", "01/01/2025|15|xe máy", ""),
    (SPEED, "Có bị tước bằng không?", "xe máy|tốc độ|15|tước", ""),
    (BASE, "Xe máy có cần mua bảo hiểm bắt buộc không?", "xe máy|bảo hiểm", "đèn đỏ"),
    (BASE, "Đi xe đạp có cần đội mũ bảo hiểm không?", "xe đạp|mũ bảo hiểm", "đèn đỏ"),
    (BASE, "Tôi muốn hỏi về đăng ký xe máy.", "?", "đèn đỏ"),
    (BASE, "Nếu đèn đã chuyển xanh thì sao?", "xanh|ô tô", "đèn đỏ"),
    ("Ô tô và xe máy vượt đèn đỏ bị phạt thế nào?", "Nếu gây tai nạn thì sao?", "?", ""),
    ("Xe máy vượt đèn đỏ bị phạt bao nhiêu?", "Còn ô tô thì sao?", "ô tô|đèn đỏ", "xe máy"),
    ("Đi xe máy không đội mũ bảo hiểm bị phạt bao nhiêu?", "Còn người ngồi sau?", "ngồi sau|mũ bảo hiểm", ""),
    ("Tôi vượt đèn đỏ bị phạt bao nhiêu?", "Xe máy", "xe máy|đèn đỏ|phạt", ""),
    (BASE, "Còn xe máy, nếu vi phạm năm 2024?", "xe máy|2024|đèn đỏ", "ô tô"),
]


async def main():
    key = load_settings(env_file=".env").anthropic_api_key.get_secret_value()
    resolver = QueryRewriter(key)
    output = Path("reports/database/P2-04-rewrite.json")
    rows = []
    spent = 0
    # Reserve 0.005 USD/request, exceeding 20k input + 512 output at standard rates.
    for i, (previous, query, expected, forbidden) in enumerate(CASES, 1):
        if spent + .005 > .10:
            break
        history = [(previous, "Vui lòng xem căn cứ pháp luật.", "answered")]
        if i == 19:
            history = [(previous, "Bạn đi xe gì?", "clarification_required")]
        start = monotonic()
        result = await resolver.resolve(query, history)
        elapsed = round(monotonic()-start, 3)
        usage = result.usage or {}
        cost = usage.get("estimated_cost_usd", .005 if usage else 0)
        spent += cost
        answer = result.query or (result.result.content or "")
        passed = (result.result is not None and result.result.answer_status == "clarification_required"
                  if expected == "?" else all(s in answer.lower() for s in expected.split("|"))
                  and (not forbidden or forbidden not in answer.lower()))
        if i == 4:
            passed = passed and "bao nhiêu" in answer.lower() and "so với" not in answer.lower()
        if i == 15:
            passed = passed and "vượt đèn xanh" not in answer.lower()
        rows.append(dict(case=i, query=query, output=answer, passed=passed, seconds=elapsed, usage=usage))
        output.write_text(json.dumps(dict(rows=rows, budget_usd=.1, charged_or_reserved_usd=round(spent,8)),
                                     ensure_ascii=False, indent=2), encoding="utf8")
        print(i, passed, elapsed, round(spent,8), flush=True)
        if usage.get("measurement") == "unknown" and i == 1 and elapsed < 4:
            break


if __name__ == "__main__":
    asyncio.run(main())
