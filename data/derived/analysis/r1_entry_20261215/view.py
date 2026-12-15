"""Build an offline, script-free comparison with the original trades."""

from pathlib import Path
from html.parser import HTMLParser
import pandas as pd

HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "summary.csv").set_index(["window", "test", "key"])
daily = pd.read_csv(HERE / "daily.csv")
book = pd.read_csv(HERE / "ledger.csv").query("window=='Q4'")
labels = {
    "A": "큰 음봉 제외",
    "B": "긴 아래꼬리 제외",
    "C": "하락 가속",
    "D": "전일 대비 하락",
    "ABCD": "네 조건 모두",
    "Dopen": "04:05 기준",
    "fixed": "3분기 선발",
    "rolling": "매월 선발",
}
why = {
    "A": "두 번째 몸통이 직전 14개 40분봉 평균 실제 범위의 1.5배 이하면 통과",
    "B": "두 번째 아래꼬리가 몸통보다 짧으면 통과. 길이가 같으면 제외",
    "C": "두 번째 몸통의 하락률이 첫 번째보다 크면 통과",
    "D": "프리장 신호만 직전 정규장 마지막 5분 종가보다 낮을 때 통과",
    "ABCD": "A·B·C·D를 모두 통과한 신호만 사용",
    "Dopen": "프리장 신호만 04:05 종가보다 낮을 때 통과. 선발에서 제외한 민감도 조건",
    "fixed": "7~9월에 선발한 B와 C를 4분기에 동시 적용",
    "rolling": "직전 두 달로 선발. 10월 B+C, 11월 B, 12월 D",
}


def q(k, test="main"):
    return s.loc[("Q4", test, k)]


def pct(r):
    return f"{100 * r:+.2f}%".replace("-", "−")


def line(key, color, width):
    values = (1 + daily[key]).cumprod() * 100
    coords = " ".join(
        f"{60 + 710 * i / 51:.1f},{290 - (v - 50) * 0.77:.1f}" for i, v in enumerate([100, *values])
    )
    assert min(values) > 50 and max(values) < 400
    return f'<polyline stroke="{color}" fill="none" stroke-width="{width}" points="{coords}"/>'


def section(k):
    r = q(k)
    ref = book[book.key == "base"].set_index("signal")
    alt = book[book.key == k].set_index("signal")
    diff = pd.concat(
        [
            ref.loc[~ref.index.isin(alt.index)].assign(kind="제외"),
            alt.loc[~alt.index.isin(ref.index)].assign(kind="신규"),
        ]
    ).sort_index()
    rows = "".join(
        f"<tr><td>{t[5:]}</td><td>{v.kind}</td><td>{v.exit[5:]}</td><td>{pct(v.ret)}</td></tr>"
        for t, v in diff.iterrows()
    )
    grid = "".join(
        f'<path d="M60 {y}H770" stroke="#dae2eb"/><text x="46" y="{y + 5}" text-anchor="end">{v}</text>'
        for v in [100, 200, 300, 400]
        for y in [290 - (v - 50) * 0.77]
    )
    ticks = "".join(
        f'<text x="{60 + 710 * (i + 1) / 51}" y="302" text-anchor="middle">{daily.session.iloc[i][5:].replace("-", "/")}</text>'
        for i in [0, 10, 20, 30, 40, 50]
    )
    cells = "".join(
        f"<div>{label}<strong>{val}</strong></div>"
        for label, val in [
            ("누적 수익", pct(r.ret)),
            ("원본 대비", f"{(r.ret - q('base').ret) * 100:+.2f}%p"),
            ("최대 낙폭", pct(r.mdd)),
            ("거래 수", f"{int(r.n)}건"),
        ]
    )
    return f"""<section id="panel{k}"><h2>{labels[k]}</h2><p>{why[k]}</p>
    <div class="cards">{cells}</div>
    <p><b>━ {labels[k]}</b>　┄ 원본　·　100에서 시작한 모의 자산</p>
    <svg viewBox="0 0 810 320" role="img" aria-label="4분기 자산 곡선">{grid}{ticks}{line(k, "#00776a", 4)}<g stroke-dasharray="6 4">{line("base", "#384966", 2.5)}</g></svg>
    <p>원본에서 빠진 익절 {int(r.lost_TP)}건 · 손절 {int(r.lost_SL)}건 ／ 새로 생긴 익절 {int(r.new_TP)}건 · 손절 {int(r.new_SL)}건</p>
    <p>편도 0.10% 적용 {pct(q(k, "cost").ret)}　|　진입만 5분 지연 {pct(q(k, "late").ret)}</p>
    <details><summary>달라진 거래 {len(diff)}건 보기 · 한국 시각</summary><table><thead><tr><th>신호</th><th>구분</th><th>종료·평가</th><th>거래 수익</th></tr></thead><tbody>{rows}</tbody></table></details></section>"""


css = """*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#1b2c43;font:16px/1.6 system-ui,sans-serif;word-break:keep-all}main{max-width:940px;margin:auto;padding:32px 18px}h1{font-size:clamp(24px,4vw,34px);margin:8px 0;letter-spacing:-1px}h2{margin:0;font-size:23px}p{margin:8px 0 16px}header{padding:22px;background:#172d49;color:white;border-radius:18px;margin-bottom:22px}small{color:#a8dbd9}section{display:none;background:white;padding:22px;border-radius:16px;margin-top:12px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.cards div{background:#edf6f4;padding:12px;border-radius:10px;font-size:14px}strong{font-size:clamp(18px,3vw,25px);display:block}b,strong{color:#00776a}input{position:absolute;opacity:0}label{display:inline-block;margin:0 5px 6px 0;padding:7px 13px;border:1px solid #ccd8e3;border-radius:20px;background:white;cursor:pointer}input:focus-visible+label{outline:3px solid orange}input:checked+label{background:#00776a;color:white}svg{width:100%;fill:#475a71;font-size:16px}summary{cursor:pointer;font-weight:bold;color:#155a6f}table{width:100%;font-size:14px;text-align:right;border-collapse:collapse}th,td{padding:6px 2px;border-bottom:1px solid #dee7ed}footer{font-size:14px;margin-top:20px;color:#4b6176}@media(max-width:600px){.cards{grid-template-columns:repeat(2,1fr)}section{padding:12px}table{font-size:12px}body{font-size:14px}}"""
css += "".join(f"#opt{k}:checked~#panel{k}{{display:block}}" for k in labels)
controls = "".join(
    f'<input type="radio" name="mode" id="opt{k}" {"checked" if k == "Dopen" else ""}><label for="opt{k}">{v}</label>'
    for k, v in labels.items()
)
html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SOXS · R1 진입 조건 비교</title><style>{css}</style>
<main><header><small>SOXS　/　R1　·　2026.10.01 – 12.11　·　51거래일</small><h1>어떤 40분 음봉을 걸러야 할까?</h1>
원본　{pct(q("base").ret)}　·　최대 낙폭 {pct(q("base").mdd)}　·　80건
<p>04:05 기준은 11월 첫 주를 빼면 우위가 사라졌습니다. 3분기 선발과 매월 선발 모두 원본에 뒤졌습니다.</p></header>
{controls}{"".join(section(k) for k in labels)}
<footer>비용 0% · 장외 보호 주문 체결 가정 · 원본 익절 51건, 손절 28건, 평가 1건. 그래프는 거래일 마지막 5분 종가로 평가하고 최대 낙폭은 보유 중 5분 종가와 청산가로 계산했습니다. 12월 14일은 별도 복기입니다. 입력 b3f94df8f76a</footer></main></html>"""
HTMLParser().feed(html)
assert html.count("<section") == html.count('type="radio"') == 8
(HERE / "compare.html").write_text(html, encoding="utf-8")
