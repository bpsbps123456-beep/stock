"use strict";
/* 실험(종이 기록) — renders /api/experiments (desk/experiments.py, docs/desk_system.md §20).
   실험 1: SOXS↔SOXL 14개 방법. 실험 2·3·4: 나스닥 가속 급등 종목 먼저 팔기(균등·1위 50%·1위 100%).
   주문 수량은 없다. app.js의 h()/mount/md/pct/cls/table/lineChart/swatch/toast/api와 semi.js의 saWhen/saDay/saPP/saKpi를 다시 쓴다. */

const EX = { data: null, request: 0, basis: "lag1", open: { trades: false, notes: false } };
const EX_COLOR = { S: "var(--s-etf)", L: "var(--s-strategy)", keep: "var(--muted)", flip: "var(--s-strategy)", rest: "var(--s-account)" };
const EX_WORLD = { S: "SOXS판", L: "SOXL판" };
const EX_RULE = { r1: "R1", v3: "쉬었다 간다", low: "안죽었다", gap: "속지마", day: "오늘도 간다", astra: "아스트라" };
const EX_WHY = { target: "목표", stop: "손절", close: "종가", time: "정해진 시각", opposite: "반대 신호", open: "보유 중" };
const EX_TONE = { "쌓는 중": "is-subtle", 기준: "is-subtle", 유지: "is-ok", 재검토: "is-alert", 중단: "is-alert", "채택 검토": "is-ok", "채택 안 함": "is-alert" };

function exSide(key, w) {
  if (!w) return ["—", ""];
  const [s, l] = w;
  if (s === 1) return ["SOXS판", "S"];
  if (l === 1) return [key === "hold" ? "SOXL 보유" : "SOXL판", "L"];
  if (s === 0 && l === 0) return ["쉬기", ""];
  return [`SOXS ${Math.round(s * 100)} · SOXL ${Math.round(l * 100)}%`, "mix"];
}
const exBadge = (key, w) => { const [text, tone] = exSide(key, w); return h("span", { class: `exp-side ${tone}` }, text); };
const exPill = (v) => h("span", { class: `status-pill ${EX_TONE[v] || ""}` }, v);

async function exLoad(refresh = false) {
  const seq = ++EX.request;
  const root = $("#exp-view");
  const btn = $("#exp-refresh");
  if (btn) { btn.disabled = true; btn.textContent = "계산 중…"; }
  if (!EX.data) {
    mount(root, flow23.root, h("div", { class: "card sa-loading", role: "status" },
      h("span", { class: "sa-spinner", "aria-hidden": "true" }), "1분봉을 이어 실험 기록을 계산하고 있어요. 10초쯤 걸려요…"));
  }
  try {
    const data = await api("/api/experiments" + (refresh ? "?refresh=1" : ""));
    if (seq !== EX.request) return;
    EX.data = data;
    exRender();
    if (refresh) toast("새 1분봉까지 이어 다시 계산했어요. 이미 적힌 기록은 바뀌지 않아요");
  } catch (error) {
    if (seq !== EX.request) return;
    const box = h("div", { class: "sa-error", role: "alert" },
      h("span", {}, "실험 기록 불러오기 실패: " + error.message),
      h("button", { class: "btn", type: "button", onclick: () => exLoad() }, "다시 시도"));
    if (EX.data) { exRender(); root.prepend(box); }
    else mount(root, flow23.root, box, accelMarket.draw(null));
  }
}

/* ------------------------------------------------------------- 1. 지금 쓸 쪽 */
function exNow(d) {
  const z = d.decision;
  if (!z) return h("section", { class: "card sa-hero is-empty" }, h("h2", {}, "아직 판정이 없어요"));
  const w = z.weights[EX.basis], rate = z.rates[EX.basis].S["20"].win;
  const now = Date.now(), begun = now >= new Date(z.start_kst).getTime(), over = now >= new Date(z.end_kst).getTime();
  const main = d.arms.filter((a) => a.group === "main");
  return h("section", { class: "card sa-hero" },
    h("header", {},
      h("div", {},
        h("div", { class: "eyebrow" }, `${md(z.asof)} 미국 종가로 판정 · 새로 사는 것에만 적용`),
        h("h2", {}, `${saDay(z.session)} 거래일에 쓸 쪽`)),
      h("div", { class: "right" }, h("span", { class: `status-pill ${over || z.late ? "is-warn" : "is-ok"}` },
        over ? "다음 판정 전" : z.late ? "시작 뒤에 적음" : `시작 전 잠금 ✓ ${saWhen(z.decided_at)}`))),
    h("div", { class: "sa-when-row" },
      h("div", { class: `sa-when${begun ? " is-done" : ""}` }, h("span", {}, "시작"), h("b", {}, saWhen(z.start_kst)), h("small", {}, "한국 시각")),
      h("span", { class: "sa-when-arrow", "aria-hidden": "true" }, "→"),
      h("div", { class: "sa-when" }, h("span", {}, "끝"), h("b", {}, saWhen(z.end_kst)), h("small", {}, "그다음 판정으로 넘어감"))),
    h("ul", { class: "exp-now" }, main.map((a) => h("li", {}, h("span", {}, a.name), exBadge(a.key, w[a.key])))),
    h("p", { class: "sa-hero-note" },
      `SOXS판 최근 20건 승률이 ${pctAbs(rate, 0)}예요. 45% 이하면 SOXL판으로 바꾸거나 쉬어요. `,
      "SOXL판은 지표 여섯 개를 SOXL에 거꾸로 적용한 거예요. 종이 기록이라 수량은 정하지 않아요."));
}

function exTrendPaper(d) {
  const t = d.trend_paper, c = EX.basis, p = t?.plan, a = p?.cases[c], s = t?.score[c];
  const action = (x) => x.skip ? "신규 진입 쉬기" : x.on ? "SOXL" : "SOXS판";
  const cell = (x) => h("td", { class: "r mono" }, x);
  return h("section", { class: "card", id: "exp-ten" },
    h("header", {}, h("h2", {}, "실험 1 · 최근 10건 추세 전환"),
      h("span", { class: "sub" }, c === "lag1" ? "한 봉 뒤" : "표시 가격")),
    h("p", {}, p ? p.session + " · " + (p.late ? "늦게 기록 · 집계 제외" : "시작 전 잠금") + " · " + saWhen(p.decided_at)
      : t ? t.start + "부터 시작 전 판정 대기" : "다시 계산하면 추세 기록이 표시됩니다."),
    a ? h("p", {}, h("b", {}, action(a)), " · SOXS판 승률 " + pctAbs(a.win, 0) + " / 평균 " + pct(a.avg)
      + " · " + p.asof + " 오후 " + pct(a.tail) + " (" + a.trend + ")" + (a.first ? " · 구간 첫 약세 뒤" : "")) : null,
    t?.issues.length ? h("p", {}, t.issues.join(" · ")) : null,
    h("p", { class: "sa-hero-note" }, "전일 마감 기준 승률 50% 이하이고 평균 수익이 0% 이하면 SOXL을 첫 거래 가능 시점부터 미국 동부 09:40까지 보유합니다. 조정안은 전날에도 전환 신호가 켜졌고 한국 17시 기준 봉 1분 뒤부터 미국 개장 10분 뒤까지 수익이 0% 이하면 새 진입을 쉽니다."),
    t?.n ? table([["방법"], ["누적", 1], ["기본 대비", 1], ["최대 낙폭", 1]],
      ["base", "adjusted"].map((k) => h("tr", {}, h("td", {}, k === "base" ? "10건 기본" : "전날 약세 후 쉬기"),
        cell(pct(s[k].cum)), cell(k === "base" ? "—" : saPP((s[k].cum - s.base.cum) * 100)), cell(pct(s[k].dd))))) : null,
    t ? h("p", { class: "sub" }, "시작 전 기록 " + t.n + "일 · 지연 제외 " + t.late + "일 · 쉬기 " + s.skips
      + "일 · 피한 손실 " + s.avoided + "회 · 놓친 수익 " + s.missed + "회 · 구간 첫 약세 뒤 " + s.first + "건") : null,
    t?.recent.length ? table([["거래일"], ["조정안"], ["전날 오후", 1], ["당일 SOXL", 1], ["기본", 1], ["조정", 1]],
      t.recent.map((r) => h("tr", {}, h("td", {}, md(r.session) + (r.late ? " 제외" : "")),
        h("td", {}, action(r.cases[c]) + (r.cases[c].first ? " · 첫 약세 뒤" : "")),
        cell(pct(r.cases[c].tail)), cell(pct(r.prices.full)), cell(pct(r.ret[c].base)), cell(pct(r.ret[c].adjusted))))) : null);
}

function exTrend(d) {
  const z = d.trend[d.trend.length - 1] || {};
  return h("section", { class: "card" },
    h("header", {}, h("h2", {}, "최근 20건 승률"), h("span", { class: "sub" }, `${md(z.day)} 종가까지 끝난 거래 · 점선은 45%`)),
    h("div", { class: "chart", id: "exp-trend" }));
}

/* -------------------------------------------------------------- 2. 방법별 성적 */
function exScore(d) {
  const w = d.decision?.weights[EX.basis] || {}, n = d.days.length;
  const rows = [];
  for (const [key, label] of Object.entries(d.groups)) {
    rows.push(h("tr", { class: "exp-group" }, h("th", { colspan: "9", scope: "colgroup" }, label)));
    for (const a of d.arms.filter((x) => x.group === key)) {
      const r = d.score[EX.basis][a.key], q = d.research[a.key] || {};
      rows.push(h("tr", { class: a.group === "main" ? "sa-top" : null },
        h("td", {}, h("b", {}, a.name), h("small", { class: "sa-sub" }, a.note)),
        h("td", {}, exBadge(a.key, w[a.key])),
        h("td", { class: `r mono ${n ? cls(r.cum) : ""}` }, n ? pct(r.cum) : "—"),
        h("td", { class: `r mono ${n ? cls(r.gap) : ""}` }, n && a.key !== "keep" ? saPP(r.gap * 100) : "—"),
        h("td", { class: "r mono" }, n ? pct(r.drawdown) : "—"),
        h("td", { class: "r mono" }, r.trades ? `${r.trades}건 ${pctAbs(r.win, 0)}` : "—"),
        h("td", { class: `r mono ${cls(q.nov)}` }, pct(q.nov)),
        h("td", { class: `r mono ${cls(q.dec)}` }, pct(q.dec)),
        h("td", {}, exPill(r.verdict))));
    }
  }
  const pick = (key, label) => h("button", { class: `btn${EX.basis === key ? " primary" : ""}`, type: "button", "aria-pressed": String(EX.basis === key),
    onclick: () => { EX.basis = key; exRender(); } }, label);
  return h("section", { class: "card" },
    h("header", {},
      h("div", { class: "title-group" }, h("h2", {}, "방법별 종이 성적"), h("span", { class: "status-pill" }, `기록 ${n}/${d.review_at}거래일`)),
      h("div", { class: "right", role: "group", "aria-label": "거래 세는 기준" }, pick("lag1", "신호 전부"), pick("shown", "화면에 뜬 것만"))),
    h("p", { class: "card-foot-note exp-note" },
      `${saDay(d.start)} 거래일부터 새로 산 것만 세요. 연구 두 칸은 11/2~12/24 과거 자료로 잰 값이라 판정에 쓰지 않아요.`,
      EX.basis === "shown" ? " ‘화면에 뜬 것만’은 아스트라를 차트에 LONG이 보인 것만 세요. 연구 칸은 신호 전부 기준이에요." : "",
      d.late ? ` 시작 뒤에 적은 날 ${d.late}일이 들어 있어요.` : ""),
    table([["방법"], ["지금"], ["기록 누적", 1], ["지금 그대로와 차이", 1], ["최대 낙폭", 1], ["거래·승률", 1], ["연구 11월~", 1], ["연구 12월", 1], ["판정"]], rows),
    h("div", { class: "eyebrow exp-gap" }, "먼저 볼 세 가지의 누적 수익"),
    h("div", { class: "chart", id: "exp-curve" }));
}

/* ------------------------------------------------------------- 3. 지표·거래 */
function exRules(d) {
  const cell = (x) => [h("td", { class: "r mono" }, x.n ? pctAbs(x.win, 0) : "—"), h("td", { class: `r mono ${cls(x.avg)}` }, x.n ? pct(x.avg, 2) : "—")];
  return h("section", { class: "card" },
    h("header", {}, h("h2", {}, "지표마다 최근 10건"), h("span", { class: "sub" }, "승률과 한 건 평균 수익 · 신호 전부")),
    table([["지표"], ["SOXS판", 1], ["평균", 1], ["SOXL판", 1], ["평균", 1]],
      d.rules.map((r) => h("tr", {}, h("td", {}, h("b", {}, r.name)), cell(r.S), cell(r.L)))),
    d.open.length
      ? h("p", { class: "card-foot-note" }, "지금 열려 있는 거래: ",
        d.open.map((q) => `${EX_RULE[q.rule]} ${EX_WORLD[q.world]} ${pct(q.ret)}`).join(", "))
      : h("p", { class: "card-foot-note" }, "지금 열려 있는 거래는 없어요."));
}

function exTrades(d) {
  const rows = d.recent.map((q) => h("tr", {},
    h("td", { class: "mono" }, saWhen(q.exit)), h("td", {}, EX_RULE[q.rule]),
    h("td", {}, h("span", { class: `exp-side ${q.world}` }, EX_WORLD[q.world])),
    h("td", { class: "r mono" }, `$${q.paid.toFixed(2)} → $${q.sold.toFixed(2)}`), h("td", {}, EX_WHY[q.why] || q.why),
    h("td", { class: `r mono ${cls(q.ret)}` }, pct(q.ret, 2))));
  return h("details", { class: "card exp-fold", open: EX.open.trades, ontoggle: (e) => { EX.open.trades = e.target.open; } },
    h("summary", {}, h("b", {}, `두 판에서 끝난 최근 거래 ${rows.length}건`), h("span", { class: "sub" }, "한국 시각 · 실제로 산 거래가 아니에요")),
    table([["끝난 때"], ["지표"], ["판"], ["산 값 → 판 값", 1], ["끝난 이유"], ["수익", 1]], rows));
}

/* --------------------------------------------------------- 4. 급등 먼저 팔기 */
function exPlanStatus(r) {
  if (r.reconstructed) return "시작 전 · 참고";
  return h("span", { data: { planFor: r.entry_date } }, exPlanText(r));
}
function exPlanText(r) {
  const status = { waiting: "진입 대기", open: "개장 · 진입 확인 전", cutoff: "조기 매도 시각 지남 · 채점 전", scoring: "채점 대기" };
  const now = Date.now(), phase = now < Date.parse(r.entry_open_kst) ? "waiting" :
    now < Date.parse(r.early_kst) ? "open" : now < Date.parse(r.exit_open_kst) ? "cutoff" : "scoring";
  return status[phase] + (r.prepared_at ? " · 비율 잠금 " + saWhen(r.prepared_at) : " · 비율 미잠금");
}

let exPhaseTimer;
function exPlanClock() {
  clearTimeout(exPhaseTimer);
  if (document.hidden || document.body.dataset.tab !== "exp") return;
  const now = Date.now();
  let next = Infinity;
  for (const r of EX.data?.early?.pending || []) {
    if (r.reconstructed) continue;
    for (const node of document.querySelectorAll("#exp-view [data-plan-for]")) {
      if (node.dataset.planFor === r.entry_date) node.textContent = exPlanText(r);
    }
    for (const stamp of [r.entry_open_kst, r.early_kst, r.exit_open_kst]) {
      const at = Date.parse(stamp);
      if (at > now) next = Math.min(next, at);
    }
  }
  if (Number.isFinite(next)) exPhaseTimer = setTimeout(exPlanClock, next - now + 50);
}
document.addEventListener("visibilitychange", exPlanClock);

function exCoverage(e, cash = []) {
  const c = e.coverage || {};
  return [["잠금 누락", c.missing], ["채점 지연", c.overdue], ["비율 사후 확인", c.unplanned], ["미진입 · 현금", cash]]
    .filter(([, days]) => days?.length).map(([note, days]) =>
      h("p", { class: "card-foot-note" }, note + " " + days.length + "일 · " + days.map(saDay).join(", ")));
}

function exEarly(d) {
  const e = d.early;
  const head = (...kids) => h("section", { class: "card", id: "exp-equal" }, h("header", {},
    h("div", { class: "title-group" }, h("h2", {}, "실험 2 · 나스닥 가속 급등 종목 먼저 팔기"), e && exPill(e.summary.verdict))), kids);
  if (!e) return head(h("p", { class: "sa-empty" }, "이번에는 계산하지 못했어요. 위 안내를 확인해 주세요."));
  const s = e.summary;
  const act = (p, at) => (p.early_share == null ? "전날 종가 확정 전"
    : p.early_share > 0 ? `${saHM(at)}에 ${p.early_share < 1 ? `${Math.round(p.early_share * 100)}% ` : ""}먼저 팔기` : "다음 날 시가까지");
  const wait = e.pending.map((r) => h("tr", {},
    h("td", {}, h("b", { class: "mono" }, saDay(r.entry_date)), h("small", { class: "sa-sub" }, exPlanStatus(r))),
    h("td", {}, h("div", { class: "exp-picks" }, r.picks.map((p) => h("span", { class: p.early_share > 0 ? "is-early" : null },
      h("b", { class: "mono" }, p.ticker), ` 전날 ${pct(p.day_ret)} · ${act(p, r.early_kst)}`))))));
  const rows = e.trades.map((r) => h("tr", {},
    h("td", {}, h("b", { class: "mono" }, saDay(r.entry_date)), h("small", { class: "sa-sub" }, r.reconstructed ? "시작 전(판정 제외)" : "")),
    h("td", {}, r.picks.filter((p) => p.early_share > 0 && p.early != null).map((p) =>
      p.ticker + (p.lag_min > 0 ? " (" + p.lag_min + "분 전 가격)" : "")).join(", ") || "없음"),
    h("td", { class: `r mono ${cls(r.ret)}` }, pct(r.ret, 2)), h("td", { class: `r mono ${cls(r.base)}` }, pct(r.base, 2)),
    h("td", { class: `r mono ${cls(r.diff_pp)}` }, saPP(r.diff_pp, 2))));
  return head(
    h("p", { class: "card-foot-note exp-note" }, e.rule), exCoverage(e),
    h("div", { class: "ui-kpis sa-kpis" },
      saKpi("하루 차이 합", s.n ? saPP(s.sum_diff_pp) : "—", s.n ? cls(s.sum_diff_pp) : "", `기록 ${s.n}진입일`),
      saKpi("먼저 팔기 누적", s.n ? pct(s.cum) : "—", s.n ? cls(s.cum) : "", `${saDay(e.start)}에 산 것부터`),
      saKpi("지금 방식 누적", s.n ? pct(s.cum_base) : "—", s.n ? cls(s.cum_base) : "", "다음 날 시가에 모두 팔기")),
    h("div", { class: "exp-two" },
      h("div", {}, h("div", { class: "eyebrow" }, "앞으로 팔 것"), wait.length ? table([["사는 날"], ["종목마다 파는 때(한국)"]], wait) : h("p", { class: "sa-empty" }, "대기 중인 기록이 없어요.")),
      h("div", {}, h("div", { class: "eyebrow" }, "채점한 기록"), rows.length
        ? table([["산 날"], ["먼저 판 종목"], ["먼저 팔기", 1], ["지금 방식", 1], ["차이", 1]], rows)
        : h("p", { class: "sa-empty" }, "첫 기록은 판 다음 날 채점돼요."))),
    h("ul", { class: "exp-list" }, e.criteria.map((x) => h("li", {}, x))));
}

function exWeighted(d, single) {
  const e = d.early, view = single ? e?.single_t1 : e?.half_t1;
  const id = single ? "exp-single" : "exp-half", allocation = single ? "1위 100%" : "1위 50%";
  const title = h("header", {}, h("div", { class: "title-group" },
    h("h2", {}, "실험 " + (single ? 4 : 3) + " · 급등주 먼저 팔기 — " + allocation), exPill("종이 기록")));
  if (!view) return h("section", { class: "card", id }, title,
    h("p", { class: "sa-empty" }, "잠금 기록과 급등주 매도 자료를 확인해 주세요. 다시 계산하면 비교가 갱신됩니다."));
  const s = view.summary;
  const metric = (label, value, sub, pp = false) =>
    saKpi(label, s.n ? (pp ? saPP(value, 2) : pct(value, 2)) : "—", s.n ? cls(value) : "", sub);
  const pending = e.pending.map((r) => h("div", { class: "half-plan" },
    h("div", { class: "eyebrow" }, saDay(r.entry_date), " · ", exPlanStatus(r)),
    h("div", { class: "half-weights" }, r.picks.map((p, i) => view.weights[i] > 0 &&
      h("div", {}, h("span", {}, (i + 1) + "위 "), h("b", { class: "mono" }, p.ticker),
        h("strong", {}, pctAbs(view.weights[i], 0)),
        h("small", {}, p.early_share == null ? "전날 종가 확인 중" :
          "전날 " + pct(p.day_ret, 2) + " · " + (p.early_share > 0
            ? saHM(r.early_kst) + "에 보유분 " + pctAbs(p.early_share, 0) + " 매도" : "다음 시가까지 보유")))))));
  const daily = view.trades.map((r) => h("tr", {},
    h("td", {}, saDay(r.entry_date), r.reconstructed && h("div", { class: "sub" }, "시작 전 · 참고")),
    h("td", { class: "r mono " + cls(r.ret) }, pct(r.ret, 2)),
    h("td", { class: "r mono " + cls(r.equal) }, pct(r.equal, 2)),
    h("td", { class: "r mono " + cls(r.gap_pp) }, saPP(r.gap_pp, 2)),
    h("td", { class: "r mono " + cls(r.base) }, pct(r.base, 2)),
    h("td", {}, h("div", { class: "exp-picks" }, r.picks.map((p) => h("span", {},
      p.rank + "위 ", h("b", { class: "mono" }, p.ticker), p.ret == null ? " 미진입" :
        " · " + pctAbs(p.weight, 1) + " × " + pct(p.ret, 2) + " → ",
      p.ret != null && h("b", { class: cls(p.contribution_pp) }, saPP(p.contribution_pp, 2)),
      p.lag_min > 0 && h("small", {}, " · " + p.lag_min + "분 전 가격")))))));
  return h("section", { class: "card", id }, title,
    h("p", { class: "card-foot-note exp-note" }, single
      ? "개장 전에 확정한 1위 한 종목에 전액 배분합니다. 1위에 진입하지 못하면 현금으로 둡니다. 전날 5·6·7·8% 문턱을 넘을 때마다 보유분의 25%씩 먼저 팔고, 나머지는 다음 시가까지 보유합니다."
      : "나스닥 가속 1위에 50%, 2·3위에 각 25%를 배분합니다. 실험 2와 같은 시각에 같은 비율로 팔아 비중 효과만 비교합니다."),
    h("div", { class: "ui-kpis sa-kpis" },
      metric(allocation + " 누적", s.cum, saDay(e.start) + "부터 · " + s.n + "회"),
      single && e.half_t1 && metric("1위 50% 대비", 100 * (s.cum - e.half_t1.summary.cum),
        s.n ? "실험 3 누적 " + pct(e.half_t1.summary.cum, 2) : "같은 시각 · 50/25/25%", true),
      metric("균등 조기 매도 대비", s.gap_pp, s.n ? "실험 2 누적 " + pct(s.cum_equal, 2) : "같은 시각 · 균등 비중", true),
      metric("공식 대비", s.base_gap_pp, s.n ? "공식 누적 " + pct(s.cum_base, 2) : "다음 시가에 모두 매도", true)),
    s.n > 0 && s.cum_hold != null && h("p", { class: "card-foot-note" },
      (single ? "같은 1위를" : "같은 비중으로") + " 다음 시가까지 보유 " + pct(s.cum_hold, 2),
      " · 조기 매도 차이 ", h("b", { class: cls(s.timing_pp) }, saPP(s.timing_pp, 2)),
      " · 최대 낙폭 " + pct(s.mdd, 2) + " · 비율 사전 잠금 " + s.planned_n + "/" + s.n + "일"),
    s.planned_n > 0 && s.planned_n < s.n && h("p", { class: "card-foot-note" },
      "사전에 잠근 날만 비교하면 누적 " + pct(s.planned_cum, 2) + " · 다음 시가 보유 대비 " + saPP(s.planned_timing_pp, 2)),
    exCoverage(e, s.cash_days), pending,
    s.n > 0 && h("details", { class: "exp-fold exp-gap" },
      h("summary", {}, h("b", {}, "종목별 누적 기여도"), h("span", { class: "sub" }, "매일의 시작 자산을 반영한 합계")),
      table([["종목"], ["진입 횟수", 1], ["누적 기여", 1]], s.contributions.map((p) =>
        h("tr", {}, h("td", {}, p.ticker), h("td", { class: "r" }, p.n),
          h("td", { class: "r mono " + cls(p.contribution_pp) }, saPP(p.contribution_pp, 2)))))),
    h("div", { class: "eyebrow exp-gap" }, "하루 수익과 종목별 기여도"),
    daily.length ? table([["진입일"], [allocation, 1], ["균등 조기 매도", 1], ["비중 효과", 1], ["공식", 1],
      ["순위 · 비중 × 종목 수익 → 기여도"]], daily) : h("p", { class: "sa-empty" }, "청산 후 종목별 결과가 표시됩니다."),
    h("p", { class: "card-foot-note" }, "모든 진입 종목의 손익을 반영합니다. 시작 전 기록은 참고용이며 누적은 시작일부터 계산합니다. 비용 0% · 한국 시각"));
}

function exNotes(d) {
  return h("details", { class: "card exp-fold", open: EX.open.notes, ontoggle: (e) => { EX.open.notes = e.target.open; } },
    h("summary", {}, h("b", {}, "판정 기준과 계산 방법"), h("span", { class: "sub" }, "실험 1")),
    h("ul", { class: "exp-list" },
      d.criteria.map((x) => h("li", {}, x)),
      h("li", {}, "지표 여섯 개에 돈을 6분의 1씩 나누고 매일 한국 아침(겨울 10시, 여름 9시)에 다시 맞춰요. 신호 1분 뒤 가격으로 사고, 한국 08~24시에만 새로 사요."),
      h("li", {}, "쪽을 바꿔도 들고 있던 거래는 원래 규칙대로 끝내요. 앞 거래가 자리를 쓰는 동안에는 반대쪽을 남은 몫만 사요."),
      h("li", {}, "‘거래마다 바로 바꾸기’는 거래가 끝날 때마다 다시 봐서, 위 표의 ‘지금’은 거래일이 시작할 때의 쪽이에요."),
      h("li", {}, "연구 보고서: ", d.reports.map((x, i) => [i ? ", " : "", h("code", {}, x)]))));
}

/* ------------------------------------------------------------------ charts */
function exDraw() {
  const d = EX.data, trend = $("#exp-trend"), curve = $("#exp-curve");
  if (!d) return;
  if (trend) lineChart(trend, {
    dates: d.trend.map((x) => x.day), baseline: 0.45, height: 330, endLabels: true, fmtY: (v) => pctAbs(v, 0), fmtTip: (v) => pctAbs(v, 0),
    series: ["S", "L"].map((k) => ({ label: EX_WORLD[k], values: d.trend.map((x) => x[k]), color: EX_COLOR[k], width: 2.2 })),
    aria: "SOXS판과 SOXL판의 최근 20건 승률",
  });
  if (!curve) return;
  if (!d.days.length) return mount(curve, h("p", { class: "sa-empty sa-chart-empty" }, `첫 거래일 ${md(d.start)}이 끝나면 선이 그려져요`));
  const names = { keep: "지금 그대로", rest: "쉬기", flip: "SOXL판으로" };
  lineChart(curve, {
    dates: [d.base_day, ...d.days], baseline: 0, height: 250, endLabels: true, fmtY: (v) => pct(v, Math.abs(v) < 0.1 && v !== 0 ? 1 : 0), fmtTip: (v) => pct(v),
    series: ["keep", "rest", "flip"].map((k) => {
      let v = 1;
      return { label: names[k], color: EX_COLOR[k], width: k === "keep" ? 1.8 : 2.3, dash: k === "keep" ? "5 4" : null,
        values: [0, ...d.curves[EX.basis][k].map((r) => (v *= 1 + r) - 1)] };
    }),
    aria: "먼저 볼 세 가지 방법의 누적 수익",
  });
}

function exFive(v) {
  const card = h("section", { class: "card", id: "exp-five" });
  const header = h("header", {}, h("div", { class: "title-group" },
    h("h2", {}, "실험 5 · 1위 100% · 프리장 + 23분"), exPill("종이 기록")),
    h("button", { class: "btn", type: "button", onclick: exRefreshFive }, "기록 갱신"));
  if (!v || v.issue) {
    mount(card, header, h("p", { class: "sa-issue" }, v?.issue || "서버 업데이트 대기"));
    return card;
  }
  const r = v.rows[0];
  const metric = (title, x, sub) => saKpi(title, v.n ? pct(x, 2) : "—", v.n ? cls(x) : "", sub);
  const result = (x) => x == null ? "—" : pct(x, 2);
  mount(card, header,
    h("div", { class: "flow-header" }, h("b", {}, saDay(r.entry), " · ", r.ticker || "1위", " · ", r.status),
      r.note && h("span", { class: "sub" }, r.note),
      r.recorded && h("span", { class: "sub" }, saHM(r.recorded) + " 기록")),
    r.time && h("p", { class: "card-foot-note exp-note" },
      "한국 ", saHM(r.time), "부터 20초간 마지막 호가를 ", saHM(r.check), " 이후 지연 시세로 확인합니다. 전날 현금이 있고 호가 차이가 1% 이내면 중간값, 그 외에는 시가로 모의 진입합니다. 첫날은 현금으로 시작합니다."),
    h("div", { class: "ui-kpis sa-kpis" },
      saKpi("채점일", v.n + "일", "", "장전 진입 " + v.pre + "일 · " + (v.n >= 40 ? "1차 점검" : "40일째 점검")),
      metric("실험 5 누적", v.cum, "매도호가 적용 " + (v.n ? result(v.ask) : "—")),
      metric("시가 + 23분", v.open, "같은 1위 · 진입 시각 비교"),
      metric("최대 낙폭", v.mdd, "채점일 누적 기준")),
    v.n > 0 && h("p", { class: "card-foot-note" }, "같은 날 누적 · 공식 ", result(v.official), " · 실험 4 ", result(v.t1)),
    h("p", { class: "card-foot-note" }, r.signal && saHM(r.signal) + " 판단 · ",
      "예약 작업이 등록된 PC에서는 탭을 닫아도 자동 기록합니다. 조기 매도 우세면 24분 시가, 아니면 다음 시가로 계산합니다. 사전 기록이나 신호가 없으면 채점하지 않습니다. 비용 0% · 실제 주문과 체결은 없습니다."),
    h("details", { class: "exp-fold" }, h("summary", {}, "일별 진입과 판정 · " + v.rows.length + "일"),
      table([["진입일"], ["1위"], ["진입 기준"], ["판정"], ["실험 5", 1], ["시가 + 23분", 1]],
        v.rows.map(x => h("tr", {}, h("td", {}, saDay(x.entry)), h("td", {}, x.ticker || "—"),
          h("td", {}, x.status, x.mid != null && " $" + x.mid.toFixed(3)),
          h("td", {}, x.note || (x.early == null ? "대기" : x.early ? "24분 시가" : "다음 시가")),
          h("td", { class: "r mono" }, result(x.ret)), h("td", { class: "r mono" }, result(x.chosen)))))));
  return card;
}

async function exRefreshFive() {
  const card = $("#exp-five");
  if (!card || document.hidden || document.body.dataset.tab !== "exp") return;
  try {
    const data = await api("/api/experiments/five");
    if (card.isConnected) {
      EX.data.five = data;
      const next = exFive(data);
      if (next.querySelector("details")) next.querySelector("details").open = !!card.querySelector("details[open]");
      card.replaceWith(next);
    }
  } catch (error) { toast("실험 5 갱신 보류 · " + error.message); }
}

function exRender() {
  const d = EX.data, root = $("#exp-view");
  if (!d || !root) return;
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));
  mount(root,
    h("section", { class: "page-heading" },
      h("div", { class: "page-heading-art" }, h("div", {},
        h("h1", {}, "실험"),
        h("p", {}, "연구에서 ‘더 지켜볼 것’으로 남은 방법을 매일 자동으로 종이 기록해요"))),
      h("div", { class: "page-meta" },
        h("div", { class: "chips", "aria-label": "자료 기준" }, chip("1분봉", `${saWhen(d.through)}까지`), chip("계산", saWhen(d.computed_at))),
        h("span", { class: "status-pill" }, "참고·관찰 전용"),
        h("button", { class: "btn", id: "exp-refresh", type: "button", onclick: () => exLoad(true) }, "↻ 다시 계산"))),
    d.issues.map((x) => h("div", { class: "banner sa-issue", role: "alert" }, h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", {}, x))),
    sectionNav("실험 바로가기", [["exp-23", "23분 흐름"], ["exp-market", "시장 방향"], ["exp-flow", "1 · 승률 전환"], ["exp-ten", "10건 추세"], ["exp-equal", "2 · 균등 조기 매도"], ["exp-half", "3 · 1위 50%"], ["exp-single", "4 · 1위 100%"], ["exp-five", "5 · 프리장 + 23분"]]),
    flow23.root, accelMarket.draw(d.market), exFive(d.five),
    h("div", { class: "sa-top-row exp-top", id: "exp-flow" }, exNow(d), exTrend(d)),
    exScore(d), exTrendPaper(d), exRules(d), exTrades(d), exEarly(d), exWeighted(d, false), exWeighted(d, true), exNotes(d));
  exPlanClock();
  exDraw();
}

window.addEventListener("desk:tab", (e) => {
  exPlanClock();
  clearInterval(EX.fiveTimer);
  if (e.detail !== "exp") return flow23.stop();
  EX.fiveTimer = setInterval(exRefreshFive, 60000);
  flow23.refresh();
  if (EX.data) exDraw(); // 숨겨진 동안 바뀐 폭으로 다시 그림
  exLoad();
});
let exResizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(exResizeTimer);
  exResizeTimer = setTimeout(() => { if (document.body.dataset.tab === "exp") exDraw(); }, 150);
});
