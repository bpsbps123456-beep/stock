"use strict";
/* 시즌 계기판 — renders /api/season as a card in the 내 계좌·주문 tab (#season, 정본 docs/desk_system.md §11.2).
   관찰용: 7종목 규칙·주문 초안을 바꾸지 않고, 매수 추천·비중·수량이 없다. 다이얼 선택은 서버가 세션마다
   처음 계산한 순간 종이 기록(season_paper.json)에 잠근다. Reuses h()/$/mount/md/pct/cls/table/lineChart from app.js. */

const SS = { data: null, loading: null, at: 0 };
const SS_PICK = { MOM: "지금 7종목", REV: "최근 5일 낙폭과대 7종목", CASH: "달러 현금" };
const SS_WHY = {
  "모멘텀 시즌": "최근 강하게 오른 종목이 그 뒤에도 계속 잘 나가는 장세예요.",
  "되돌림 시즌": "많이 오른 종목이 쉬고, 최근 빠진 종목이 반등하는 장세예요.",
  "전환 의심": "장세 성격이 바뀌려는 조짐이 보여요. 조금 더 지켜볼 구간이에요.",
  "급락 경계": "반도체 지수(SOXX)가 20일 평균 아래로 내려와 변동성에 주의할 구간이에요.",
};
const SS_HIST_NAME = {
  "현행 7종목": "지금 7종목",
  "최근 5일 최하위 7종목": "최근 5일 낙폭과대 7종목",
  "성격 다이얼": "성격 전환 모의",
  "두 다이얼": "안전장치 포함 모의",
  "QQQ": "나스닥100 (QQQ)",
};

function ssNum(v, d = 2) { return v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d); }

async function ssLoad(force) {
  if (SS.loading) return SS.loading;
  SS.loading = fetch("/api/season" + (force ? "?refresh=1" : ""), { cache: "no-store" })
    .then(async (r) => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.statusText); return j; })
    .then((d) => { SS.data = d; ssRender(); if (force) toast("시즌 계기판을 다시 계산했어요"); })
    .catch((e) => {
      SS.data = {
        error: /not found/i.test(e.message)
          ? "시즌 계기판을 보려면 데스크 서버를 다시 켜야 해요. 실행 창을 닫고 ‘야간데스크.cmd’를 다시 실행해 주세요."
          : "시즌 계기판을 계산하지 못했어요. " + e.message,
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
      h("p", { class: "muted" }, "7종목 계산이 끝나면 지금 장세 성격을 알려 드려요…"));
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
    ? `최근 전환: ${md(p.switches[p.switches.length - 1].date)} → ${SS_PICK[p.switches[p.switches.length - 1].to]}`
    : "올해 전환 없음");
  const seasonTone = d.season.label === "모멘텀 시즌" ? "mom" : d.season.label === "급락 경계" ? "down" : "rev";
  const seasonWhy = SS_WHY[d.season.label] || d.season.why;

  const kpis = h("div", { class: "ui-kpis ss-kpis" },
    tile("지금 장세", d.season.label, seasonWhy, `ss-season ss-${seasonTone}`),
    tile("흐름 점수 (20일 기준)", ssNum(d.ic.h20_k20),
      "오르던 종목이 20일 뒤에도 더 올랐는지 봐요 (−1~+1 · 양수면 추세 우세)", cls(d.ic.h20_k20)),
    tile("빠른 흐름 점수 (10일 기준)", ssNum(d.ic.h10_k10),
      "10일 단위로 장세 변화를 더 빠르게 재는 점수예요", cls(d.ic.h10_k10)),
    tile("SOXX 20일선 위치", d.soxx.up == null ? "—" : d.soxx.up ? "평균 위" : "평균 아래",
      `${md(d.as_of)} 종가 ${usd(d.soxx.close)} · 20일 평균 ${usd(d.soxx.sma20)}`, d.soxx.up ? "up" : "down"),
    tile(`성격 전환 모의 (${md(d.session)})`, SS_PICK[p1.pick],
      `20일 흐름이 음수면 낙폭과대 7종목으로 바꿔요 · ${lastSwitch(p1)}`),
    tile(`안전장치 포함 모의 (${md(d.session)})`, SS_PICK[p2.pick],
      `SOXX가 20일선 아래면 현금 대피, 위면 10일 흐름 따라 선택해요 · ${lastSwitch(p2)}`));

  const basket = (title, obj) => h("div", { class: "ss-basket" },
    h("div", { class: "ui-ctl-label" }, title),
    Object.keys(obj).length
      ? h("div", { class: "ss-tags" }, Object.entries(obj).sort((a, b) => b[1] - a[1])
          .map(([t, w]) => h("span", { class: "tag", title: `비중 ${pctAbs(w)}` }, `${t} ${pctAbs(w, 0)}`)))
      : h("p", { class: "muted", style: "margin:4px 0 0;font-size:12.5px" }, "해당 종목이 없어요"));

  const hist = h("div", { class: "ss-panel" },
    h("div", { class: "ui-ctl-label" }, "2026 과거 시뮬레이션 (참고)"),
    table([["전략 비교"], ["1/2 이후", 1], ["7/1 이후", 1], ["최대 하락폭", 1]],
      d.history.map((r) => h("tr", {},
        h("td", {}, SS_HIST_NAME[r.name] || r.name),
        h("td", { class: `r ${cls(r.ret)}` }, pct(r.ret)),
        h("td", { class: `r ${cls(r.since_jul)}` }, pct(r.since_jul)),
        h("td", { class: "r down" }, pct(r.mdd))))));

  const pp = d.paper || {};
  const paper = h("div", { class: "ss-panel" },
    h("div", { class: "ui-ctl-label" }, pp.sessions ? `실시간 모의 기록 (${md(pp.start)}부터)` : "실시간 모의 기록"),
    !pp.sessions
      ? h("p", { class: "muted", style: "margin:6px 0 0;font-size:13px" },
          `첫 기록으로 ${md(pp.start || d.session)} 선택을 저장해 뒀어요. 그날 장이 끝나면 성적 채점이 시작돼요.`)
      : table([["모의 전략"], ["누적 수익", 1]],
          [["성격 전환 모의", pp.dial1], ["안전장치 포함 모의", pp.dial2], ["지금 7종목", pp.MOM],
            ["최근 5일 낙폭과대 7종목", pp.REV], ["나스닥100 (QQQ)", pp.QQQ]]
            .map(([n, v]) => h("tr", {}, h("td", {}, n), h("td", { class: `r ${cls(v)}` }, pct(v))))),
    pp.missing && pp.missing.length
      ? h("p", { class: "card-foot-note" }, `데스크가 꺼져 빠진 날 ${pp.missing.length}일(직전 선택 유지로 계산): ${pp.missing.slice(-5).map(md).join(", ")}`)
      : null,
    d.after_open
      ? h("p", { class: "card-foot-note" }, `${md(d.session)} 선택은 개장 뒤에 처음 저장됐어요(계산에는 ${md(d.as_of)} 종가까지만 썼어요).`)
      : null);

  mount(host,
    h("div", { class: "ss-head" },
      h("div", {},
        h("div", { class: "eyebrow" }, `시즌 계기판 · ${md(d.as_of)} 종가 기준 · 계산 ${d.computed_at.slice(5, 16).replace("T", " ")}`),
        h("h2", {}, "지금 장세는 ", h("span", { class: `ss-season ss-${seasonTone}` }, d.season.label)),
        h("p", {}, "추세 전략이 잘 통하는 장세인지 미리 살펴보고, 모의 전환 기록을 매일 쌓고 있어요. 실제 주문에는 바로 반영되지 않아요.")),
      h("div", { class: "ss-head-actions" },
        h("span", { class: "status-pill" }, "관찰·모의 기록"),
        h("button", { class: "btn", type: "button", title: "장세 점수를 다시 계산해요", onclick: (e) => { e.currentTarget.disabled = true; ssLoad(true); } }, "↻ 다시 계산"))),
    kpis,
    d.ic_res ? h("p", { class: "ss-res" },
      "참고 (지금 60일 강세 점수 기준 흐름) · 20일 ",
      h("b", { class: `mono ${cls(d.ic_res.h20_k20)}` }, ssNum(d.ic_res.h20_k20)),
      " · 10일 ",
      h("b", { class: `mono ${cls(d.ic_res.h10_k10)}` }, ssNum(d.ic_res.h10_k10)),
      " — 현재 7종목 점수로 같은 방식을 잰 관찰값이에요. 위 모의 선택은 120일 기준 점수로 고정해 뒀어요.") : null,
    h("div", { class: "ss-grid" },
      h("div", { class: "ss-panel" },
        h("div", { class: "ui-ctl-label" }, "최근 90거래일 모멘텀 흐름 (0 아래면 오르던 종목이 쉬는 구간이에요)"),
        h("div", { class: "legend", style: "margin-bottom:8px" },
          h("span", {}, swatch("var(--ss-ic20)", "height:3px"), "20일 기준 (성격 전환)"),
          h("span", {}, swatch("var(--ss-ic10)", "height:3px"), "10일 기준 (안전장치 포함)")),
        h("div", { class: "chart", id: "ss-chart" })),
      h("div", { class: "ss-panel" },
        basket(`${md(d.session)} 지금 7종목 바스켓`, d.baskets.MOM),
        basket(`${md(d.session)} 최근 5일 낙폭과대 7종목`, d.baskets.REV))),
    h("div", { class: "ss-grid" }, hist, paper),
    h("details", { class: "notes-panel" },
      h("summary", {}, "계기판 읽는 법과 한계 자세히 보기"),
      h("footer", { class: "notes" }, d.notes.map((n) => h("p", {}, n)))));
  ssDrawChart();
}

function ssDrawChart() {
  const host = $("#ss-chart");
  if (!host || !SS.data || SS.data.error || document.body.dataset.tab !== "desk") return;
  const c = SS.data.chart;
  lineChart(host, {
    dates: c.days, height: 220, aria: "최근 90거래일 모멘텀 흐름 추이",
    series: [
      { label: "20일 기준", values: c.ic20, color: "var(--ss-ic20)", width: 1.9 },
      { label: "10일 기준", values: c.ic10, color: "var(--ss-ic10)", width: 1.6 },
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
  window.addEventListener("desk:tab", (e) => { if (e.detail === "desk") ssDrawChart(); });
  window.addEventListener("desk:theme", ssDrawChart);
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(ssDrawChart, 150); });
})();
