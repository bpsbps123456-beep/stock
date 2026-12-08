"use strict";
/* 시즌 계기판 — renders /api/season in 전략·시즌 관찰 탭 (#season, 정본 docs/desk_system.md §11.2).
   관찰용: 7종목 규칙·주문 초안을 바꾸지 않는다. Reuses h()/$/mount/md/pct/cls/table/lineChart/svg from app.js. */

const SS = { data: null, loading: null, at: 0 };
const SS_PICK = { MOM: "지금 7종목", REV: "최근 5일 급락 7종목", CASH: "달러 현금" };
const SS_WHY = {
  "모멘텀 시즌": "강세 종목이 계속 오르는 추세장",
  "되돌림 시즌": "오른 종목이 쉬고 빠진 종목이 반등",
  "전환 의심": "장세 성격 변화 조짐 · 관찰 구간",
  "급락 경계": "SOXX 20일선 아래 · 변동성 주의",
};
const SS_HIST_NAME = {
  "현행 7종목": "지금 7종목",
  "최근 5일 최하위 7종목": "최근 5일 급락 7종목",
  "성격 다이얼": "성격 전환 모의",
  "두 다이얼": "안전장치 포함 모의",
  "QQQ": "나스닥100 (QQQ)",
};

function ssNum(v, d = 2) { return v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d); }

function ssCompass(label) {
  // Semi-circle 4-zone gauge: 급락 경계(-67°), 되돌림(-22°), 전환 의심(+22°), 모멘텀(+67°)
  const angleMap = { "급락 경계": -66, "되돌림 시즌": -22, "전환 의심": 22, "모멘텀 시즌": 66 };
  const deg = angleMap[label] ?? 0;
  const wrap = h("div", { class: "ss-compass", role: "img", "aria-label": `현재 장세 ${label}` });
  const s = svg("svg", { viewBox: "0 0 120 68", fill: "none" }, wrap);
  const arcs = [
    ["M12 58 A48 48 0 0 1 32 19", "var(--down)", label === "급락 경계" ? 1 : 0.32],
    ["M36 16 A48 48 0 0 1 58 10", "var(--ss-rev)", label === "되돌림 시즌" ? 1 : 0.32],
    ["M62 10 A48 48 0 0 1 84 16", "var(--accent)", label === "전환 의심" ? 1 : 0.32],
    ["M88 19 A48 48 0 0 1 108 58", "var(--up)", label === "모멘텀 시즌" ? 1 : 0.32],
  ];
  for (const [d, col, op] of arcs) {
    svg("path", { d, stroke: col, "stroke-width": "8", "stroke-linecap": "round", opacity: String(op) }, s);
  }
  const needle = svg("g", { transform: `translate(60, 58) rotate(${deg})` }, s);
  svg("line", { x1: "0", y1: "0", x2: "0", y2: "-36", stroke: "var(--accent)", "stroke-width": "2.6", "stroke-linecap": "round" }, needle);
  svg("circle", { cx: "60", cy: "58", r: "5", fill: "var(--accent)" }, s);
  svg("circle", { cx: "60", cy: "58", r: "2", fill: "var(--surface)" }, s);
  return wrap;
}

async function ssLoad(force) {
  if (SS.loading) return SS.loading;
  SS.loading = fetch("/api/season" + (force ? "?refresh=1" : ""), { cache: "no-store" })
    .then(async (r) => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.statusText); return j; })
    .then((d) => { SS.data = d; ssRender(); if (force) toast("시즌 계기판을 다시 계산했어요"); })
    .catch((e) => {
      SS.data = {
        error: /not found/i.test(e.message)
          ? "데스크 서버를 다시 켜 주세요."
          : "시즌 계기판 계산 실패: " + e.message,
      };
      ssRender();
    })
    .finally(() => { SS.loading = null; });
  return SS.loading;
}

function ssRender() {
  const host = $("#season");
  if (!host) return;
  const d = SS.data;
  if (!d) {
    mount(host, h("div", { class: "eyebrow" }, "시즌 계기판 · 관찰용"),
      h("p", { class: "muted" }, "장세 계산 중…"));
    return;
  }
  if (d.error) {
    mount(host, h("div", { class: "eyebrow" }, "시즌 계기판 · 관찰용"),
      h("p", { class: "err" }, d.error));
    return;
  }

  const tile = (label, value, sub, klass) => h("div", { class: "ui-kpi" },
    h("div", { class: "ui-kpi-label" }, label),
    h("div", { class: `ui-kpi-value ${klass || ""}` }, value),
    h("div", { class: "ui-kpi-sub" }, sub));

  const p1 = d.picks.dial1, p2 = d.picks.dial2;
  const lastSwitch = (p) => (p.switches.length
    ? `최근 ${md(p.switches[p.switches.length - 1].date)} → ${SS_PICK[p.switches[p.switches.length - 1].to]}`
    : "전환 없음");
  const seasonTone = d.season.label === "모멘텀 시즌" ? "mom" : d.season.label === "급락 경계" ? "down" : "rev";
  const seasonWhy = SS_WHY[d.season.label] || d.season.why;

  const kpis = h("div", { class: "ui-kpis ss-kpis" },
    tile("지금 장세", d.season.label, seasonWhy, `ss-season ss-${seasonTone}`),
    tile("추세 지속력 (20일)", ssNum(d.ic.h20_k20), "양수면 추세 우세 (−1~+1)", cls(d.ic.h20_k20)),
    tile("단기 추세 (10일)", ssNum(d.ic.h10_k10), "10일 빠른 장세 신호", cls(d.ic.h10_k10)),
    tile("SOXX 20일선", d.soxx.up == null ? "—" : d.soxx.up ? "평균 위" : "평균 아래",
      `${usd(d.soxx.close)} / 20일 ${usd(d.soxx.sma20)}`, d.soxx.up ? "up" : "down"),
    tile(`성격 전환 모의 (${md(d.session)})`, SS_PICK[p1.pick], lastSwitch(p1)),
    tile(`안전장치 모의 (${md(d.session)})`, SS_PICK[p2.pick], lastSwitch(p2)));

  const group = (title, obj) => h("div", { class: "ss-basket" },
    h("div", { class: "ui-ctl-label" }, title),
    Object.keys(obj).length
      ? h("div", { class: "ss-tags" }, Object.entries(obj).sort((a, b) => b[1] - a[1])
          .map(([t, w]) => h("span", { class: "tag", title: `비중 ${pctAbs(w)}` }, `${t} ${pctAbs(w, 0)}`)))
      : h("p", { class: "muted", style: "margin:4px 0 0;font-size:12px" }, "해당 종목 없음"));

  const hist = h("div", { class: "ss-panel" },
    h("div", { class: "ui-ctl-label" }, "2026 과거 시뮬레이션"),
    table([["전략"], ["1/2~", 1], ["7/1~", 1], ["최악 낙폭", 1]],
      d.history.map((r) => h("tr", {},
        h("td", {}, SS_HIST_NAME[r.name] || r.name),
        h("td", { class: `r ${cls(r.ret)}` }, pct(r.ret)),
        h("td", { class: `r ${cls(r.since_jul)}` }, pct(r.since_jul)),
        h("td", { class: "r down" }, pct(r.mdd))))));

  const pp = d.paper || {};
  const paper = h("div", { class: "ss-panel" },
    h("div", { class: "ui-ctl-label" }, pp.sessions ? `실시간 모의 (${md(pp.start)}~)` : "실시간 모의 기록"),
    !pp.sessions
      ? h("p", { class: "muted", style: "margin:6px 0 0;font-size:12.5px" }, `${md(pp.start || d.session)} 선택 저장됨 · 마감 뒤 채점 시작`)
      : table([["모의 전략"], ["누적 수익", 1]],
          [["성격 전환 모의", pp.dial1], ["안전장치 모의", pp.dial2], ["지금 7종목", pp.MOM],
            ["최근 5일 급락 7종목", pp.REV], ["나스닥100 (QQQ)", pp.QQQ]]
            .map(([n, v]) => h("tr", {}, h("td", {}, n), h("td", { class: `r ${cls(v)}` }, pct(v))))),
    pp.missing && pp.missing.length
      ? h("p", { class: "card-foot-note" }, `미실행 ${pp.missing.length}일(직전 유지): ${pp.missing.slice(-5).map(md).join(", ")}`)
      : null,
    d.after_open
      ? h("p", { class: "card-foot-note" }, `${md(d.session)} 선택은 개장 뒤 저장 (${md(d.as_of)} 종가 기준)`)
      : null);

  mount(host,
    h("div", { class: "ss-head" },
      h("div", { class: "ss-head-main" },
        ssCompass(d.season.label),
        h("div", {},
          h("div", { class: "eyebrow" }, `시즌 계기판 · ${md(d.as_of)} 종가`),
          h("h2", {}, "지금 장세: ", h("span", { class: `ss-season ss-${seasonTone}` }, d.season.label)),
          h("p", {}, seasonWhy))),
      h("div", { class: "ss-head-actions" },
        h("span", { class: "status-pill" }, "관찰·주문 미반영"),
        h("button", { class: "btn", type: "button", onclick: (e) => { e.currentTarget.disabled = true; ssLoad(true); } }, "↻ 다시 계산"))),
    kpis,
    d.ic_res ? h("p", { class: "ss-res" },
      "60일 강세 점수 참고 · 20일 ",
      h("b", { class: `mono ${cls(d.ic_res.h20_k20)}` }, ssNum(d.ic_res.h20_k20)),
      " · 10일 ",
      h("b", { class: `mono ${cls(d.ic_res.h10_k10)}` }, ssNum(d.ic_res.h10_k10))) : null,
    h("div", { class: "ss-grid" },
      h("div", { class: "ss-panel" },
        h("div", { class: "ui-ctl-label" }, "최근 90일 추세 흐름 (0 아래면 쉬어가는 장)"),
        h("div", { class: "legend", style: "margin-bottom:6px" },
          h("span", {}, swatch("var(--ss-ic20)", "height:3px"), "20일 기준"),
          h("span", {}, swatch("var(--ss-ic10)", "height:3px"), "10일 기준")),
        h("div", { class: "chart", id: "ss-chart" })),
      h("div", { class: "ss-panel" },
        group(`${md(d.session)} 지금 7종목 구성`, d.baskets.MOM),
        group(`${md(d.session)} 최근 5일 급락 7종목`, d.baskets.REV))),
    h("div", { class: "ss-grid" }, hist, paper),
    h("details", { class: "notes-panel" },
      h("summary", {}, "계기판 기준·한계 자세히 보기"),
      h("footer", { class: "notes" }, d.notes.map((n) => h("p", {}, n)))));
  ssDrawChart();
}

function ssDrawChart() {
  const host = $("#ss-chart");
  if (!host || !SS.data || SS.data.error || document.body.dataset.tab !== "lab") return;
  const c = SS.data.chart;
  lineChart(host, {
    dates: c.days, height: 215, aria: "최근 90거래일 모멘텀 흐름 추이",
    series: [
      { label: "20일", values: c.ic20, color: "var(--ss-ic20)", width: 1.9 },
      { label: "10일", values: c.ic10, color: "var(--ss-ic10)", width: 1.6 },
      { label: "0", values: c.days.map(() => 0), color: "var(--ink-3, var(--line-2))", width: 1, context: true },
    ],
    fmtY: (v) => v.toFixed(1), fmtTip: (v) => ssNum(v),
  });
}

(function ssBoot() {
  document.addEventListener("desk:state", () => {
    if (SS.loading) return;
    if (!SS.data || SS.data.error || Date.now() - SS.at > 3600e3) { SS.at = Date.now(); ssLoad(false); }
  });
  window.addEventListener("desk:tab", (e) => { if (e.detail === "lab") ssDrawChart(); });
  window.addEventListener("desk:theme", ssDrawChart);
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(ssDrawChart, 150); });
})();
