"use strict";
/* 시즌 계기판(성격 다이얼) — renders /api/season inside the 후보 순위 card (#rank > #season, 정본 docs/desk_system.md §11.2).
   관찰용: 7종목 규칙·주문 초안을 바꾸지 않는다. 2026-12-08 성격 다이얼만 남기고(급락 경계·두 다이얼·사후 재생표 삭제)
   TIME 주간 7종목의 대안 옵션이라 같은 날 후보 순위 카드 안으로 옮겼다(사용자 제안).
   Reuses h()/$/mount/md/pct/cls/table/lineChart/swatch/toast/pctAbs from app.js. */

const SS = { data: null, loading: null, at: 0 };
const SS_PICK = { MOM: "지금 7종목", REV: "최근 5일 급락 7종목" };
const SS_WHY = {
  "모멘텀 시즌": "강세 종목이 계속 오르는 추세장",
  "되돌림 시즌": "오른 종목이 쉬고 빠진 종목이 반등",
};

function ssNum(v, d = 2) { return v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d); }

async function ssLoad(force) {
  if (SS.loading) return SS.loading;
  SS.loading = fetch("/api/season" + (force ? "?refresh=1" : ""), { cache: "no-store" })
    .then(async (r) => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.statusText); return j; })
    .then((d) => { SS.data = d; ssRender(); if (force) toast("성격 다이얼을 다시 계산했어요"); })
    .catch((e) => {
      SS.data = {
        error: /not found/i.test(e.message)
          ? "데스크 서버를 다시 켜 주세요."
          : "성격 다이얼 계산 실패: " + e.message,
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
    mount(host, h("div", { class: "eyebrow" }, "시험 옵션 · 성격 다이얼"),
      h("p", { class: "muted" }, "장세 계산 중…"));
    return;
  }
  if (d.error) {
    mount(host, h("div", { class: "eyebrow" }, "시험 옵션 · 성격 다이얼"),
      h("p", { class: "err" }, d.error));
    return;
  }
  if (!d.pick) {  // 화면 파일만 새것이고 서버는 옛 계산 코드일 때(야간데스크.cmd는 켜진 서버를 다시 쓴다)
    mount(host, h("div", { class: "eyebrow" }, "시험 옵션 · 성격 다이얼"),
      h("p", { class: "err" }, "데스크 서버가 이전 버전이에요. '야간 데스크 — 이 창을 닫으면 꺼집니다' 서버 창을 닫고 다시 켜 주세요."));
    return;
  }

  const tile = (label, value, sub, klass) => h("div", { class: "ui-kpi" },
    h("div", { class: "ui-kpi-label" }, label),
    h("div", { class: `ui-kpi-value ${klass || ""}` }, value),
    h("div", { class: "ui-kpi-sub" }, sub));

  const p = d.pick;
  const last = p.switches.length ? p.switches[p.switches.length - 1] : null;
  const seasonTone = d.season.label === "모멘텀 시즌" ? "mom" : "rev";

  const kpis = h("div", { class: "ui-kpis ss-kpis" },
    tile("추세 지속력 (20일)", ssNum(d.ic), "양수면 추세 우세 (−1~+1)", cls(d.ic)),
    tile(`성격 다이얼 (${md(d.session)})`, SS_PICK[p.pick],
      last ? `최근 ${md(last.date)} → ${SS_PICK[last.to]}` : "전환 없음"));

  const group = (title, obj) => h("div", { class: "ss-basket" },
    h("div", { class: "ui-ctl-label" }, title),
    Object.keys(obj).length
      ? h("div", { class: "ss-tags" }, Object.entries(obj).sort((a, b) => b[1] - a[1])
          .map(([t, w]) => h("span", { class: "tag", title: `비중 ${pctAbs(w)}` }, `${t} ${pctAbs(w, 0)}`)))
      : h("p", { class: "muted", style: "margin:4px 0 0;font-size:12px" }, "해당 종목 없음"));

  const pp = d.paper || {};
  const paper = h("div", { class: "ss-panel" },
    h("div", { class: "ui-ctl-label" }, pp.sessions ? `실시간 모의 (${md(pp.start)}~)` : "실시간 모의 기록"),
    !pp.sessions
      ? h("p", { class: "muted", style: "margin:6px 0 0;font-size:12.5px" }, `${md(pp.start || d.session)} 선택 저장됨 · 마감 뒤 채점 시작`)
      : table([["모의 전략"], ["누적 수익", 1]],
          [["성격 다이얼", pp.dial1], ["지금 7종목", pp.MOM], ["최근 5일 급락 7종목", pp.REV], ["나스닥100 (QQQ)", pp.QQQ]]
            .map(([n, v]) => h("tr", {}, h("td", {}, n), h("td", { class: `r ${cls(v)}` }, pct(v))))),
    pp.missing && pp.missing.length
      ? h("p", { class: "card-foot-note" }, `미실행 ${pp.missing.length}일(직전 유지): ${pp.missing.slice(-5).map(md).join(", ")}`)
      : null,
    d.after_open
      ? h("p", { class: "card-foot-note" }, `${md(d.session)} 선택은 개장 뒤 저장 (${md(d.as_of)} 종가 기준)`)
      : null);

  mount(host,
    h("div", { class: "ss-head" },
      h("div", {},
        h("div", { class: "eyebrow" }, `시험 옵션 · 성격 다이얼 · ${md(d.as_of)} 종가`),
        h("h3", {}, "지금 장세: ", h("span", { class: `ss-season ss-${seasonTone}` }, d.season.label),
          ` → ${SS_PICK[p.pick]} 쪽`),
        h("p", {}, SS_WHY[d.season.label] || d.season.why)),
      h("div", { class: "ss-head-actions" },
        h("span", { class: "status-pill" }, "채택 전 시험·주문 미반영"),
        h("button", { class: "btn", type: "button", onclick: (e) => { e.currentTarget.disabled = true; ssLoad(true); } }, "↻ 다시 계산"))),
    h("p", { class: "ss-lead" },
      "위 7종목 규칙의 대안 옵션이에요. 모멘텀 성적이 음수가 되면 '최근 5일 급락 7종목'으로 바꿔 드는 규칙을 11/20부터 실제 결과로 채점해요. "
      + "7종목 모드(SOXX 100일선 위)일 때만 의미가 있고, 방어 모드에서는 어느 쪽도 사지 않아요."),
    kpis,
    h("div", { class: "ss-grid" },
      h("div", { class: "ss-panel" },
        h("div", { class: "ui-ctl-label" }, "최근 90일 추세 지속력 (0 아래면 되돌림)"),
        h("div", { class: "chart", id: "ss-chart" })),
      h("div", { class: "ss-panel" },
        group(`${md(d.session)} 지금 7종목 구성`, d.baskets.MOM),
        group(`${md(d.session)} 최근 5일 급락 7종목`, d.baskets.REV))),
    paper,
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
    dates: c.days, height: 215, aria: "최근 90거래일 추세 지속력 추이",
    series: [
      { label: "20일", values: c.ic20, color: "var(--ss-ic20)", width: 1.9 },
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
