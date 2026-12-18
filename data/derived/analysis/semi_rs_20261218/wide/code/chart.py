"""wide/compare.html: 유니버스 6개 가속 상위 3 누적수익(비용 0%). 7월 이후·11월 이후가 주 판(2026-12-19 사용자 결정),
2026 전체는 참고 판. 표 보기 포함.
인라인 SVG, 마우스를 올리면 그날 값(세로선 + 말풍선). 색은 dataviz 기본 범주 순서(검증 통과, 라이트 대비 경고 → 표 보기 제공).
실행: py chart.py"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
RES = os.path.join(W, "results", "main")
NAMES = {"U51": "반도체 51(지금 규칙)", "U115": "AI 115", "N100": "나스닥 거래대금 상위 100",
         "N500": "나스닥 상위 500", "NLIQ": "나스닥 전체(≥$5·≥$10M)", "NALL": "나스닥 거의 전체(≥$1·≥$1M)"}
ORDER = list(NAMES)
PANELS = [("7월 이후 — 7/1~12/17 진입 (회색 = 11월 이후)", "2026-07-01", "2026-12-17", "2026-11-02"),
          ("11월 이후 — 11/2~12/17 진입", "2026-11-02", "2026-12-17", None),
          ("참고: 2026 전체 1/2~12/17 (상반기 반도체 폭등장 포함, 판정에 안 씀)", "2026-01-02", "2026-12-17", "2026-07-01")]
REC = os.path.join(W, "results", "recent")


def series(a, b):
    out = {}
    for u in ORDER:
        r = pd.read_parquet(os.path.join(RES, f"daily_{u}_K3.parquet"))["ret"]
        r = r[(r.index >= a) & (r.index <= b)]
        out[u] = ((1 + r).cumprod() - 1) * 100
    q = pd.read_parquet(os.path.join(RES, "bench.parquet"))["QQQ"].reindex(out["U51"].index).fillna(0)
    out["QQQ"] = ((1 + q).cumprod() - 1) * 100
    return out


def svg_panel(pid, title, a, b, shade):
    s = series(a, b)
    dates = list(s["U51"].index)
    Wd, H, L, T, B = 900, 360, 56, 18, 30
    mn, mx = min(v.min() for v in s.values()), max(v.max() for v in s.values())
    step = 10 if mx - mn <= 120 else 25 if mx - mn <= 300 else 50
    lo = float(np.floor(mn / step) * step)
    hi = float(np.ceil(mx / step) * step)
    x = lambda i: L + (Wd - L - 10) * i / (len(dates) - 1)
    y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    g = [f'<h2>{title}</h2><div class="wrap"><svg id="{pid}" viewBox="0 0 {Wd} {H}" width="100%" role="img" aria-label="{title}">']
    if shade:
        i0 = dates.index(next(d for d in dates if d >= shade))
        g.append(f'<rect x="{x(i0):.1f}" y="{T}" width="{Wd - 10 - x(i0):.1f}" height="{H - T - B}" class="shade"/>')
    for v in np.arange(lo, hi + 1, step):
        g.append(f'<line x1="{L}" x2="{Wd - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{"zero" if v == 0 else "grid"}"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" class="ax" text-anchor="end">{v:+.0f}%</text>')
    for i, d in enumerate(dates):
        if i == 0 or dates[i - 1][:7] != d[:7]:
            g.append(f'<text x="{x(i):.1f}" y="{H - B + 18}" class="ax" text-anchor="middle">{int(d[5:7])}월</text>')
    keys = ["QQQ"] + ORDER[::-1]  # U51을 맨 위에 그린다
    for k in keys:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(s[k].values))
        cls = "s-qqq" if k == "QQQ" else f"s{ORDER.index(k) + 1}"
        w = 3 if k == "U51" else 2
        g.append(f'<polyline points="{pts}" class="ln {cls}" stroke-width="{w}"/>')
    g.append(f'<line class="cross" x1="0" x2="0" y1="{T}" y2="{H - B}" visibility="hidden"/>'
             f'<rect class="hit" x="{L}" y="{T}" width="{Wd - L - 10}" height="{H - T - B}" fill="transparent"/>')
    g.append("</svg><div class='tip' hidden></div></div>")
    # 범례(끝값 포함): 라이트 모드 대비 경고 → 이름과 값을 글자로 보인다
    g.append('<div class="legend">')
    for k in ORDER + ["QQQ"]:
        cls = "s-qqq" if k == "QQQ" else f"s{ORDER.index(k) + 1}"
        nm = NAMES.get(k, "QQQ(같은 시가→시가)")
        g.append(f'<span><i class="sw {cls}"></i>{nm} <b>{s[k].iloc[-1]:+.1f}%</b></span>')
    g.append("</div>")
    data = {"dates": dates, "L": L, "R": Wd - 10, "keys": ORDER + ["QQQ"],
            "names": {**NAMES, "QQQ": "QQQ"}, "vals": {k: [round(float(v), 1) for v in s[k].values] for k in ORDER + ["QQQ"]}}
    return "".join(g), data


def table_recent():
    rs = json.load(open(os.path.join(REC, "summary.json"), encoding="utf-8"))
    per = [("H2", "7월 이후 7/1~12/17"), ("N2", "11월 이후 11/2~12/17"), ("Q3", "7~9월"), ("Q4", "10/1~12/17"),
           ("H1", "참고: 1~6월(판정 안 씀)")]
    h = ['<h2>표 보기 — 최근 장세 누적수익 %(괄호: 반도체 51 대비 %p)</h2><table><tr><th>구간</th>']
    h += [f"<th>{NAMES[u]}</th>" for u in ORDER] + ["<th>QQQ</th></tr>"]
    for p, nm in per:
        row = rs["table"][p]
        h.append(f"<tr><td>{nm}</td>")
        for u in ORDER:
            v = row[u]
            h.append(f'<td>{v["cum"]:+.1f}' + ("" if u == "U51" else f' <small>({v["delta_vs_U51_pp"]:+.1f})</small>') + "</td>")
        h.append(f'<td>{row["QQQ"]:+.1f}</td></tr>')
    h.append("</table>")
    crit = rs["criteria"]
    h.append('<p class="note">최근 장세 판정 6개(7월 이후·11월 이후·7~9월과 10월 이후 둘 다·7월 이후 최고의 하루 빼기·1위 종목 빼기·11월 이후 최고의 하루 빼기) — '
             + " · ".join(f'{NAMES[u]} {crit[u]["n_pass"]}/6' for u in ORDER[1:]) + "</p>")
    return "".join(h)


def table():
    sm = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
    per = [("P1", "1~4월(처음 보는 구간)"), ("P2", "5~6월"), ("P3", "7~10월"), ("P4", "11/2~12/17"), ("Q4", "가장 최근 분기"),
           ("Y26", "2026 전체"), ("Y25", "2025(보조)")]
    h = ['<h2>참고 표 — 처음 판정(2026 전체·1~4월·2025 포함, 2026-12-19 사용자 결정으로 판정에 안 씀)</h2><table><tr><th>구간</th>']
    h += [f"<th>{NAMES[u]}</th>" for u in ORDER] + ["<th>QQQ</th></tr>"]
    for p, nm in per:
        row = sm["periods"][p]
        h.append(f"<tr><td>{nm}</td>")
        for u in ORDER:
            v = row[u]
            h.append(f'<td>{v["cum"]:+.1f}' + ("" if u == "U51" else f' <small>({v["delta_vs_U51_pp"]:+.1f})</small>') + "</td>")
        h.append(f'<td>{row["QQQ"]:+.1f}</td></tr>')
    h.append("</table>")
    crit = sm["criteria"]
    h.append('<p class="note">사전 판정 6개(2026 전체·가장 최근 분기·1~4월·2025·최고의 하루 빼기·월별 7/12) — '
             + " · ".join(f'{NAMES[u]} {sum(crit[u]["pass"])}/6' for u in ORDER[1:]) + ".</p>")
    return "".join(h)


JS = r"""
const DATA = __DATA__;
for (const [pid, d] of Object.entries(DATA)) {
  const svg = document.getElementById(pid), wrap = svg.parentElement, tip = wrap.querySelector('.tip');
  const cross = svg.querySelector('.cross'), hit = svg.querySelector('.hit');
  const n = d.dates.length;
  function show(ev) {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const i = Math.max(0, Math.min(n - 1, Math.round((p.x - d.L) / (d.R - d.L) * (n - 1))));
    const xx = d.L + (d.R - d.L) * i / (n - 1);
    cross.setAttribute('x1', xx); cross.setAttribute('x2', xx); cross.setAttribute('visibility', 'visible');
    while (tip.firstChild) tip.removeChild(tip.firstChild);
    const h = document.createElement('div'); h.className = 'th'; h.textContent = d.dates[i] + ' 진입까지 누적'; tip.appendChild(h);
    const order = d.keys.slice().sort((a, b) => d.vals[b][i] - d.vals[a][i]);
    for (const k of order) {
      const r = document.createElement('div'); r.className = 'tr';
      const sw = document.createElement('i'); sw.className = 'sw ' + (k === 'QQQ' ? 's-qqq' : 's' + (d.keys.indexOf(k) + 1));
      const nm = document.createElement('span'); nm.textContent = d.names[k];
      const v = document.createElement('b'); v.textContent = (d.vals[k][i] >= 0 ? '+' : '') + d.vals[k][i].toFixed(1) + '%';
      r.append(sw, nm, v); tip.appendChild(r);
    }
    tip.hidden = false;
    const box = wrap.getBoundingClientRect();
    let left = ev.clientX - box.left + 14; if (left > box.width - 250) left = ev.clientX - box.left - 260;
    tip.style.left = left + 'px'; tip.style.top = '24px';
  }
  hit.addEventListener('pointermove', show);
  hit.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); });
}
"""

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e8e8e8;--zero:#9c9c9c;--shade:#f1f1f1;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--sq:#8c8c8c}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2e2e2e;--zero:#666;--shade:#242424;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--sq:#8c8c8c}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2e2e2e;--zero:#666;--shade:#242424;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--sq:#8c8c8c}
body{margin:0;background:var(--surface-1)}
.viz-root{font-family:'Malgun Gothic',sans-serif;max-width:940px;margin:0 auto;padding:16px 14px 30px;color:var(--text-primary);background:var(--surface-1)}
h1{font-size:19px;margin:6px 0 4px}h2{font-size:14.5px;margin:22px 0 6px}p{font-size:13.5px;line-height:1.6;color:var(--text-secondary);margin:6px 0}
.wrap{position:relative}.grid{stroke:var(--grid)}.zero{stroke:var(--zero)}.shade{fill:var(--shade)}.ax{font-size:11px;fill:var(--text-secondary)}
.ln{fill:none;stroke-linejoin:round;stroke-linecap:round}.s1{stroke:var(--s1);background:var(--s1)}.s2{stroke:var(--s2);background:var(--s2)}
.s3{stroke:var(--s3);background:var(--s3)}.s4{stroke:var(--s4);background:var(--s4)}.s5{stroke:var(--s5);background:var(--s5)}
.s6{stroke:var(--s6);background:var(--s6)}.s-qqq{stroke:var(--sq);stroke-dasharray:5 4;background:var(--sq)}
.cross{stroke:var(--text-secondary);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;margin:4px 0 0}.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:14px;height:4px;border-radius:2px}
.tip{position:absolute;min-width:230px;background:var(--surface-1);border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);pointer-events:none}
.tip .th{color:var(--text-secondary);margin-bottom:4px}.tip .tr{display:grid;grid-template-columns:18px 1fr auto;align-items:center;gap:4px;line-height:1.7}
table{border-collapse:collapse;font-size:12.5px;width:100%;margin-top:4px}th,td{border-bottom:1px solid var(--grid);padding:5px 6px;text-align:right}
th:first-child,td:first-child{text-align:left}small{color:var(--text-secondary)}.note{font-size:13px}
"""


def main():
    parts, data = [], {}
    for j, (t, a, b, sh) in enumerate(PANELS):
        h, dd = svg_panel(f"p{j}", t, a, b, sh)
        parts.append(h)
        data[f"p{j}"] = dd
    man = json.load(open(os.path.join(W, "inputs_manifest.json"), encoding="utf-8"))
    pp = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))["pick_profile"]
    sys_path = os.path.abspath(os.path.join(W, "../../../../.."))
    import sys
    sys.path.insert(0, sys_path)
    from gbrc import manifest
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>가속 상위 3 — 유니버스를 넓히면?</title><style>{CSS}</style><body><div class="viz-root">
<h1>반도체 '2일 가속' 상위 3을 나스닥 전체로 넓히면? — 같은 규칙, 유니버스만 바꿈(비용 0%)</h1>
<p>규칙 S2|60m|W2|K3: t일 종가에 판단 → t+1 시가 매수 → t+2 시가 매도. 유니버스 평균은 순위에서 지워지므로 순위는 종목 자체의 가속이고, 유니버스는 후보 명단만 바꾼다. 입력 {manifest.sha12(man)}. 마우스를 올리면 그날 값.</p>
{''.join(parts)}
{table_recent()}
{table()}
<p>넓힐수록 고른 종목이 작고 들뜬 종목이 된다(나스닥 거의 전체: 고른 날 거래대금 중앙값 ${pp["NALL"]["median_dv20_musd"]}M, 하루 ±30% 넘는 거래 {pp["NALL"]["abs_ret_gt_30pct"]}건 · 반도체 51은 ${pp["U51"]["median_dv20_musd"]}M·{pp["U51"]["abs_ret_gt_30pct"]}건). 7~9월엔 반도체 51이 앞섰고, 10월부터 거래대금 상위 100·500·AI 115가 앞섰다.</p>
</div><script>{JS.replace('__DATA__', json.dumps(data, ensure_ascii=False))}</script></body></html>"""
    open(os.path.join(W, "compare.html"), "w", encoding="utf-8").write(html)
    print("ok", {k: v["vals"]["U51"][-1] for k, v in data.items()})


if __name__ == "__main__":
    main()
