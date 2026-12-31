"use strict";
/* 나스닥 가속(종이 기록) — renders /api/semi-accel.
   공식: 나스닥 상위 100 '2일 상대강도 가속 상위 3'(2026-12-19 사용자 채택, 연구 semi_rs_20261218/wide).
   비교: 반도체 51 같은 규칙(2026-12-18 시작, d.compare). 같은 잠긴 순위로 상위 1·3·5도 함께 채점한다.
   1) 다음 시가에 살 3종목 + 개장 전 기록 잠금 상태   2) 시가 교체(팔기·계속 보유·새로 사기)
   3) 종이 기록 성적(유니버스 평균 대비, 40건 뒤 판정) + 비교 기록(상위 1·3·5, 반도체 51)
   1.5) 상위 20 — 무슨 회사·최근 뉴스·업종 동반(/api/semi-accel/context, 표시 전용, desk/accel_context.py)
   4) 가속 순위 전체   5) 연구 근거   6) 계산 방법·주의
   수량·비중은 다루지 않는다(같은 금액 1/3씩만). 7종목 주문 규칙과 따로다.
   Reuses h()/svg()/$/mount/md/pct/cls/table/lineChart/swatch/toast/api from app.js. */

const SA = { data: null, request: 0, open: { more: false, notes: false },
  ctx: null, ctxKey: null, ctxAt: 0, ctxRequest: 0, ctxState: "idle", ctxError: null };
const SA_LOCK = {
  locked: ["is-ok", (lock) => `개장 전 기록 잠금 ✓ ${saHM(lock.locked_at)}`],
  // 나스닥 상위 100은 결정일 일봉(장후 거래 포함)이 확정된 뒤 잠근다(wait_until, desk/semi_accel.py MEMBERS_AFTER)
  pending: ["is-warn", (lock) => (lock.wait_until ? `기록 대기 · ${saHM(lock.wait_until)} 뒤 자동 잠금` : "기록 대기(개장 전 자동)")],
  missed: ["is-alert", () => "개장 전에 기록 못 함 — 성적에서 제외"],
};
const SA_STATUS = { closed: ["채점 끝", "is-subtle"], holding: ["보유 중", "is-accent"], waiting: ["매수 전", ""] };
// 청산 시가(09:30~10:00)가 없을 때 쓴 대체 청산 가격(desk/semi_accel.py fallback_exit)
const SA_EXIT = { after_10: "매도일 10시 뒤 첫 봉 시가", last_close: "매도일 전 마지막 종가" };
const SA_VERDICT = {
  building: ["status-pill", (n, need) => `기록 쌓는 중 ${n}/${need}`],
  holding: ["status-pill is-ok", () => "유지 — 평균보다 앞서요"],
  review: ["status-pill is-alert", () => "재검토 — 평균보다 못해요"],
};

/* --------------------------------------------------------------- formatting */
const SA_KST = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", year: "numeric", month: "numeric", day: "numeric",
  weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
function saParts(value) {
  if (!value) return null;
  const d = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(d.getTime())) return null;
  const p = Object.fromEntries(SA_KST.formatToParts(d).map((x) => [x.type, x.value]));
  return { y: +p.year, m: +p.month, d: +p.day, dow: p.weekday, hm: `${p.hour}:${p.minute}` };
}
const saWhen = (iso) => { const p = saParts(iso); return p ? `${p.m}/${p.d}(${p.dow}) ${p.hm}` : "—"; };
const saHM = (iso) => saParts(iso)?.hm || "—";
const saSign = (v) => (v > 0 ? "+" : v < 0 ? "−" : "");
const saNum = (v, d = 3) => (v == null ? "—" : `${saSign(v)}${Math.abs(v).toFixed(d)}`);
const saPP = (v, d = 1) => (v == null ? "—" : `${saSign(v)}${Math.abs(v).toFixed(d)}%p`);
const saPctPts = (v, d = 1) => (v == null ? "—" : `${saSign(v)}${Math.abs(v).toFixed(d)}%`); // 이미 % 단위인 값
const saDay = (s) => { if (!s) return "—"; const [y, m, d] = s.split("-").map(Number); return `${m}/${d}(${"일월화수목금토"[new Date(Date.UTC(y, m - 1, d)).getUTCDay()]})`; };
const saRange = (key) => {
  const [a, b] = String(key).split("~");
  return b ? `${a.slice(0, 4)} ${md(a)}~${md(b)}` : key;
};

/* 사는 시각까지 남은 날로 제목을 고른다: 오늘 밤 / 내일 밤 / M/D(요일) 밤, 시가가 지났으면 보유 중. */
function saHeroTitle(sig) {
  const n = sig.picks.length;
  const e = saParts(sig.entry_open_kst);
  const t = saParts(new Date());
  if (!e || !t) return [`다음 시가에 살 ${n}종목`, false];
  if (Date.now() >= new Date(sig.entry_open_kst).getTime()) return [`${e.m}/${e.d}(${e.dow}) 시가에 산 ${n}종목`, true];
  const gap = Math.round((Date.UTC(e.y, e.m - 1, e.d) - Date.UTC(t.y, t.m - 1, t.d)) / 864e5);
  const when = gap <= 0 ? "오늘 밤" : gap === 1 ? "내일 밤" : `${e.m}/${e.d}(${e.dow}) 밤`;
  return [`${when} 시가에 살 ${n}종목`, false];
}

/* ------------------------------------------------------------------- load */
async function saLoad(refresh = false) {
  const seq = ++SA.request;
  const root = $("#semi-view");
  const btn = $("#sa-refresh");
  if (btn) { btn.disabled = true; btn.textContent = refresh ? "계산 중…" : "불러오는 중…"; }
  if (!SA.data) {
    mount(root, h("div", { class: "card sa-loading", role: "status" },
      h("span", { class: "sa-spinner", "aria-hidden": "true" }),
      refresh ? "5분봉을 다시 받아 가속 순위를 계산하고 있어요…" : "가속 순위와 종이 기록을 불러오고 있어요…"));
  }
  try {
    const data = await api("/api/semi-accel" + (refresh ? "?refresh=1" : ""));
    if (seq !== SA.request) return;
    SA.data = data;
    saRender();
    saLoadContext(refresh);
    // 잠긴 기록이 있으면 서버는 순위를 다시 받지 않고(잠금은 고치지 않는다) 채점만 다시 확인한다.
    if (refresh) toast(data.signal?.lock?.state === "locked"
      ? "잠긴 기록은 그대로 두고 채점 상태를 다시 확인했어요"
      : "5분봉을 다시 받아 가속 순위를 새로 계산했어요");
  } catch (error) {
    if (seq !== SA.request) return;
    const box = h("div", { class: "sa-error", role: "alert" },
      h("span", {}, "가속 자료 불러오기 실패: " + error.message),
      h("button", { class: "btn", type: "button", onclick: () => saLoad() }, "다시 시도"));
    if (SA.data) { saRender(); root.prepend(box); }
    else mount(root, box);
  }
}

/* 상위 20 회사 설명·최근 뉴스(표시 전용). 결정일·순위가 같으면 10분 안에는 다시 묻지 않는다(서버는 30분 캐시). */
const SA_CTX_FRESH = 10 * 60 * 1000;
const saRanked = (d) => [...(d?.signal?.ranking || [])].sort((a, b) => a.rank - b.rank);
async function saLoadContext(force = false) {
  const sig = SA.data?.signal;
  if (!sig?.ranking?.length) return;
  const tickers = saRanked(SA.data).map((r) => r.ticker);
  const key = `${sig.decision_date}|${tickers.join(",")}`;
  if (!force && SA.ctxKey === key && (SA.ctxState === "loading" || (SA.ctx && Date.now() - SA.ctxAt < SA_CTX_FRESH))) return;
  const seq = ++SA.ctxRequest;
  SA.ctxKey = key;
  SA.ctxState = "loading";
  if (force) saRender();
  try {
    const q = new URLSearchParams({ date: sig.decision_date, tickers: tickers.join(",") });
    if (force) q.set("refresh", "1");
    const ctx = await api(`/api/semi-accel/context?${q}`);
    if (seq !== SA.ctxRequest) return;
    Object.assign(SA, { ctx, ctxAt: Date.now(), ctxState: "ok", ctxError: null });
  } catch (error) {
    if (seq !== SA.ctxRequest) return;
    Object.assign(SA, { ctxState: "error", ctxError: error.message });
  }
  saRender();
}
/* 지금 결정일의 회사 정보 {티커: item}(없으면 빈 사전) */
function saProfiles(d) {
  const ctx = SA.ctx;
  if (!ctx || ctx.decision !== d?.signal?.decision_date) return {};
  return Object.fromEntries(ctx.items.map((x) => [x.ticker, x]));
}

/* 유니버스 이름(공식 트랙 rule에서, 종목 수 포함). 예전 응답(반도체 51 하나)도 그대로 그린다. */
const saUni = (d) => d?.rule?.label || `반도체 ${d?.rule?.universe_n ?? 51}`;
const saDV = (v) => (v == null ? null : `$${Math.round(v).toLocaleString("en-US")}M`);
/* 종목 설명: 회사 한 줄 설명(watchlist.COMPANY_PROFILES)이 있으면 그것, 없으면 반도체 51 소분류, 그다음 20일 거래대금 중앙값. */
const saDesc = (p, prof) => prof?.desc || (p.sub ? `반도체 · ${p.sub}` : (saDV(p.dv20_musd) ? `거래대금 ${saDV(p.dv20_musd)}/일` : "—"));

/* ------------------------------------------------------------ 1. 오늘 3종목 */
function saPick(p, uni, prof) {
  const desc = saDesc(p, prof);
  return h("li", { class: "sa-pick" },
    h("span", { class: "sa-rank", title: `가속 ${p.rank}위` }, String(p.rank)),
    h("div", { class: "sa-pick-name" },
      h("b", { class: "mono" }, p.ticker),
      h("small", { title: prof?.name ? `${prof.name} — ${desc}` : desc }, desc)),
    h("dl", { class: "sa-pick-stats" },
      h("div", { title: "최근 2일 기울기 − 앞 2일 기울기" }, h("dt", {}, "가속"), h("dd", { class: "mono" }, saNum(p.s2))),
      h("div", { title: `${uni} 평균 대비 최근 2일 수익` }, h("dt", {}, "2일 상대수익"),
        h("dd", { class: `mono ${cls(p.rel2d)}` }, pct(p.rel2d)))));
}

function saHero(d) {
  const sig = d.signal;
  if (!sig) {
    return h("section", { class: "card sa-hero is-empty" },
      h("div", { class: "eyebrow" }, "다음 시가에 살 종목"),
      h("h2", {}, "아직 판단할 신호가 없어요"),
      h("p", { class: "sa-hero-note" },
        "미국장 종가 뒤(한국 이른 아침) 5분봉이 모이면 가속 순위를 계산해요. 위의 ‘↻ 다시 계산’으로 바로 받아 볼 수도 있어요."));
  }
  const lock = sig.lock || { state: "pending" };
  const [tone, label] = SA_LOCK[lock.state] || SA_LOCK.pending;
  const [title, bought] = saHeroTitle(sig);
  return h("section", { class: `card sa-hero lock-${lock.state}` },
    h("header", {},
      h("div", {},
        h("div", { class: "eyebrow" }, `${saDay(sig.decision_date)} 종가로 판단 · 같은 금액 1/3씩`),
        h("h2", {}, title)),
      h("div", { class: "right" }, h("span", { class: `status-pill ${tone}` }, label(lock)))),
    h("div", { class: "sa-when-row" },
      h("div", { class: `sa-when${bought ? " is-done" : ""}` },
        h("span", {}, bought ? "산 때" : "사는 때"), h("b", {}, saWhen(sig.entry_open_kst)), h("small", {}, "정규장 시가")),
      h("span", { class: "sa-when-arrow", "aria-hidden": "true" }, "→"),
      h("div", { class: "sa-when" },
        h("span", {}, "파는 때"), h("b", {}, saWhen(sig.exit_open_kst)), h("small", {}, "이틀째 시가"))),
    sig.picks.length
      ? h("ol", { class: "sa-picks", "aria-label": "가속 상위 종목" }, sig.picks.map((p) => saPick(p, saUni(d), saProfiles(d)[p.ticker])))
      : h("p", { class: "sa-empty" }, "신호가 나온 종목이 없어요."),
    h("p", { class: "sa-hero-note" },
      "세 종목을 같은 금액(1/3씩)으로 산 것으로 기록해요. 참고·관찰용이라 매수 수량이나 비중은 정하지 않아요."));
}

/* -------------------------------------------------------------- 2. 시가 교체 */
function saTransition(d) {
  const sig = d.signal;
  const card = (...kids) => h("section", { class: "card sa-swap" },
    h("header", {}, h("h2", {}, "시가 교체"),
      sig && h("span", { class: "sub" }, `${saWhen(sig.entry_open_kst)} 시가에`)),
    kids);
  if (!sig) return card(h("p", { class: "sa-empty" }, "신호가 나오면 무엇을 팔고 살지 보여 드려요."));
  const tr = d.transition || { sell: [], keep: [], buy: sig.picks.map((p) => p.ticker) };
  const col = (label, list, tone) => h("div", { class: `sa-swap-col ${tone}` },
    h("div", { class: "sa-swap-head" }, h("b", {}, label), h("span", { class: "sa-count" }, String(list.length))),
    list.length
      ? h("div", { class: "sa-chips" }, list.map((t) => h("span", { class: `tag mono ${tone}` }, t)))
      : h("p", { class: "sa-none" }, "없음"));
  const hold = d.holding;
  return card(
    h("div", { class: "sa-swap-grid" },
      col("팔기", tr.sell || [], "sell"),
      col("계속 보유", tr.keep || [], "keep"),
      col("새로 사기", tr.buy || [], "buy")),
    h("p", { class: "sa-swap-foot" },
      hold
        ? [`지금 보유: ${md(hold.decision_date)} 판단 → ${md(hold.entry_date)} 시가에 산 `,
           h("b", { class: "mono" }, (hold.tickers || []).join(", ")),
           ". 이 시가에 새 3종목으로 바꿔요."]
        : "이전 기록이 없어 새로 사기만 있어요."),
    h("p", { class: "sa-swap-foot muted" }, "바꾼 뒤에도 세 종목을 같은 금액(1/3씩)으로 계산해요."));
}

/* ------------------------------------------------------------ 3. 종이 기록 */
function saKpi(label, value, tone, sub) {
  return h("div", { class: "ui-kpi" },
    h("div", { class: "ui-kpi-label" }, label),
    h("div", { class: `ui-kpi-value ${tone || ""}` }, value),
    sub && h("div", { class: "ui-kpi-sub" }, sub));
}

function saPaper(d) {
  const paper = d.paper || {};
  const s = paper.summary || {};
  const trades = paper.trades || [];
  const need = s.review_at ?? d.rule?.review_at ?? 40;
  const n = s.n_closed || 0;
  const has = n > 0;
  const [vClass, vText] = SA_VERDICT[s.verdict] || SA_VERDICT.building;
  const universe = saUni(d);
  const done = Math.min(100, Math.round((n / need) * 100));

  const rows = trades.map((t) => {
    const [stLabel, stTone] = SA_STATUS[t.status] || [t.status, "is-subtle"];
    const picks = t.picks && t.picks.length ? t.picks : (t.tickers || []).map((ticker) => ({ ticker }));
    return h("tr", { class: `st-${t.status}` },
      h("td", {},
        h("b", { class: "mono" }, md(t.decision_date)),
        h("small", { class: "sa-sub" }, `${md(t.entry_date)} 매수 → ${md(t.exit_date)} 매도`
          + (t.exit_type === "fallback" ? " · 대체 매도가" : ""))),
      h("td", { class: "sa-trade-picks" }, picks.map((p) => h("span", {
        class: "sa-trade-pick",
        title: p.entry != null
          ? `${p.ticker} 매수 $${p.entry}${p.exit != null ? ` · 매도 $${p.exit}` : ""}${SA_EXIT[p.exit_type] ? ` (${SA_EXIT[p.exit_type]})` : ""}`
          : p.ticker,
      }, h("b", { class: "mono" }, p.ticker), h("small", { class: cls(p.ret) }, p.ret != null ? pct(p.ret) : "")))),
      h("td", {}, h("span", { class: `status-pill ${stTone}` }, stLabel)),
      h("td", { class: `r mono ${cls(t.ret)}` }, pct(t.ret)),
      h("td", { class: "r mono", title: t.soxx != null ? `SOXX ${pct(t.soxx)}` : null }, pct(t.ew)),
      h("td", { class: `r mono ${cls(t.excess_pp)}` }, h("b", {}, saPP(t.excess_pp))));
  });

  return h("section", { class: "card sa-paper", id: "sa-paper" },
    h("header", {},
      h("div", { class: "title-group" },
        h("h2", {}, "종이 기록 성적"),
        h("span", { class: vClass }, vText(n, need))),
      h("span", { class: "sub" }, `${universe}종목을 같은 시가에 고르게 산 평균과 비교 · 비용 0%`)),
    h("div", { class: "ui-kpis sa-kpis" },
      saKpi("누적 수익", has ? pct(s.cum_ret) : "—", has ? cls(s.cum_ret) : "", `채점 ${n}건 · 같은 금액 1/3씩`),
      saKpi(`${universe} 평균`, has ? pct(s.cum_ew) : "—", has ? cls(s.cum_ew) : "", "같은 시가에 고르게 샀을 때"),
      saKpi("평균과 차이", has ? saPP(s.cum_excess_pp) : "—", has ? cls(s.cum_excess_pp) : "", "누적 수익 − 평균"),
      saKpi("평균을 이긴 날", has ? `${s.wins ?? 0}/${n}` : "—", "",
        has ? `${Math.round(((s.wins ?? 0) / n) * 100)}%` : "채점된 기록이 아직 없어요")),
    h("div", { class: "sa-progress" },
      h("div", { class: "sa-progress-top" },
        h("b", {}, `${need}건 중 ${n}건`),
        h("span", {}, `${need}건 뒤 차이가 0 이하면 재검토`)),
      h("div", {
        class: "progress-bar", role: "progressbar", "aria-label": "판정까지 모은 기록",
        "aria-valuemin": "0", "aria-valuemax": String(need), "aria-valuenow": String(n),
      }, h("i", { style: `width:${done}%` }))),
    h("div", { class: "sa-paper-grid" },
      h("div", { class: "sa-curve-box" },
        h("div", { class: "eyebrow" }, "누적 수익 흐름 (매도일 기준)"),
        h("div", { class: "chart sa-curve", id: "sa-curve" })),
      h("div", { class: "sa-trades" },
        h("div", { class: "eyebrow" }, `기록 ${trades.length}건 · 최근 순`),
        rows.length
          ? table([["판단일"], ["3종목"], ["상태"], ["수익", 1], ["평균", 1], ["차이", 1]], rows)
          : h("p", { class: "sa-empty" }, "아직 기록이 없어요. 개장 전에 자동으로 첫 기록을 잠가요."))));
}

function saFirstExit(d) {
  const open = (d.paper?.trades || []).filter((t) => t.status !== "closed")
    .sort((a, b) => (a.decision_date || "").localeCompare(b.decision_date || ""));
  return open[0]?.exit_date || d.signal?.exit_date || null;
}

function saDrawCurve() {
  const host = $("#sa-curve");
  const d = SA.data;
  if (!host || !d) return;
  const curve = d.paper?.curve || [];
  if (!curve.length) {
    const first = saFirstExit(d);
    mount(host, h("p", { class: "sa-empty sa-chart-empty" },
      first ? `첫 기록은 ${md(first)} 시가에 팔린 뒤 채점돼요` : "첫 기록이 시가에 팔린 뒤 채점돼요"));
    return;
  }
  // 첫 매수일을 0%에서 시작하는 점으로 더해 한 건만 있어도 선이 보이게 한다.
  const closed = (d.paper?.trades || []).filter((t) => t.status === "closed")
    .sort((a, b) => (a.entry_date || "").localeCompare(b.entry_date || ""));
  const start = closed[0]?.entry_date;
  const pts = start && start < curve[0].date ? [{ date: start, strategy: 0, ew: 0 }, ...curve] : curve;
  const universe = saUni(d);
  lineChart(host, {
    dates: pts.map((p) => p.date),
    series: [
      { label: `${universe} 평균`, values: pts.map((p) => p.ew), color: "var(--muted)", width: 1.8, dash: "5 4" },
      { label: "가속 상위 3", values: pts.map((p) => p.strategy), color: "var(--s-strategy)", width: 2.4 },
    ],
    fmtY: (v) => pct(v, Math.abs(v) < 0.1 && v !== 0 ? 1 : 0),
    fmtTip: (v) => pct(v),
    baseline: 0,
    endLabels: true,
    height: 230,
    aria: `종이 기록 누적 수익: 가속 상위 3 ${pct(pts.at(-1).strategy)}, ${universe} 평균 ${pct(pts.at(-1).ew)}`,
  });
}

/* ---------------------------------------------------------- 3b. 비교 기록
   같은 잠긴 순위로 채점한 상위 1·3·5(몇 종목을 살지 정하려는 비교)와, 같은 규칙의 반도체 51(이전 방법). */
function saCompare(d) {
  const s = d.paper?.summary || {};
  const n = s.n_closed || 0;
  const kc = s.k_cum || {};
  const kw = s.k_wins || {};
  const ks = (d.rule?.ks || []).map(String);
  const cmp = d.compare;
  const cs = cmp?.paper?.summary || {};
  const cn = cs.n_closed || 0;
  const rows = ks.map((k) => h("tr", { class: k === String(d.rule?.k ?? 3) ? "sa-top" : null },
    h("td", {}, h("b", {}, `상위 ${k}`), k === String(d.rule?.k ?? 3) ? h("small", { class: "sa-sub" }, " 공식") : null),
    h("td", { class: "r mono" }, String(n)),
    h("td", { class: `r mono ${n ? cls(kc[k]) : ""}` }, n && kc[k] != null ? pct(kc[k]) : "—"),
    h("td", { class: "r mono" }, n && kw[k] != null ? `${kw[k]}/${n}` : "—")));
  if (cmp) {
    const sig = cmp.signal;
    rows.push(h("tr", { class: "sa-cmp-row" },
      h("td", {}, h("b", {}, `${cmp.rule?.label || "반도체 51"} 상위 3`), h("small", { class: "sa-sub" }, " 이전 방법"),
        sig?.picks?.length ? h("small", { class: "sa-sub mono" }, ` · ${md(sig.decision_date)} → ${sig.picks.map((p) => p.ticker).join(", ")}`) : null),
      h("td", { class: "r mono" }, String(cn)),
      h("td", { class: `r mono ${cn ? cls(cs.cum_ret) : ""}` }, cn ? pct(cs.cum_ret) : "—"),
      h("td", { class: "r mono" }, cn ? `${cs.wins ?? 0}/${cn}` : "—")));
  }
  if (!rows.length) return null;
  return h("section", { class: "card sa-compare", id: "sa-compare" },
    h("header", {},
      h("h2", {}, "비교 기록"),
      h("span", { class: "sub" }, "같은 시가·같은 금액 나눔 · 비용 0% · 몇 종목을 살지와 이전 방법을 앞으로의 기록으로 견줘요")),
    table([["기록"], ["채점", 1], ["누적 수익", 1], ["평균을 이긴 날", 1]], rows),
    h("p", { class: "sa-swap-foot muted" },
      `상위 1·5는 공식 기록과 같은 개장 전 잠금 순위에서 계산해요. 반도체 51 줄의 ‘평균’은 반도체 51종목 평균이에요.`));
}

/* ------------------------------------------- 1.5 상위 20 — 무슨 회사·최근 뉴스 */
// 호재 = 빨강(--up), 악재 = 파랑(--down)으로 데스크 관례를 따르고, 늘 한국어 꼬리표 글자를 함께 보인다.
const SA_TONE = { pos: "is-pos", neg: "is-neg", neu: "is-neu" };
const saTone = (tag, tone, n) => h("span", { class: `sa-tone ${SA_TONE[tone] || "is-neu"}` }, n > 1 ? `${tag} ${n}` : tag);

function saCtxItem(r, x, isPick) {
  const news = x?.news || [];
  const none = x && x.news_total === 0;
  return h("li", { class: `sa-ctx-item${isPick ? " is-pick" : ""}` },
    h("div", { class: "sa-ctx-head" },
      h("span", { class: "sa-ctx-rank", title: `가속 ${r.rank}위` }, String(r.rank)),
      h("b", { class: "mono" }, r.ticker),
      h("span", { class: "sa-ctx-name" }, x?.name || ""),
      x?.group && h("span", { class: "sa-ctx-group" }, x.group),
      h("span", { class: `sa-ctx-ret mono ${cls(r.ret2d)}`, title: "최근 2일 수익 (유니버스 평균 대비는 가속 순위 표)" }, `2일 ${pct(r.ret2d)}`)),
    h("p", { class: `sa-ctx-desc${x?.known === false ? " is-unknown" : ""}` }, x?.desc || "설명 미등록 — 회사 이름과 아래 뉴스로 확인하세요"),
    ((x?.tags || []).length > 0 || (x?.peers || []).length > 0) && h("div", { class: "sa-ctx-tags" },
      (x.tags || []).map((t) => saTone(t.tag, t.tone, t.n)),
      (x.peers || []).length ? h("span", { class: "sa-ctx-peers" }, `같은 업종 상위 20: ${x.peers.join("·")}`) : null),
    news.length
      ? h("ul", { class: "sa-ctx-news" }, news.map((n) => h("li", {},
          saTone(n.tag, n.tone),
          n.url
            ? h("a", { href: n.url, target: "_blank", rel: "noopener noreferrer", title: n.summary || n.headline }, n.headline)
            : h("span", { title: n.summary || n.headline }, n.headline),
          h("time", { class: "mono", datetime: n.time_kst }, saWhen(n.time_kst)),
          n.after_decision && h("small", { class: "sa-after", title: "결정일 종가 뒤 기사 — 이번 순위의 원인은 아니에요" }, "결정 뒤"))))
      : h("p", { class: "sa-ctx-none" }, none
          ? ((x.peers || []).length ? "이 기간 회사 이름이 든 뉴스가 없어요 — 같은 업종이 함께 오른 흐름일 수 있어요"
                                    : "이 기간 회사 이름이 든 뉴스가 없어요 — 시장 수급·테마 흐름일 수 있어요")
          : "뉴스를 불러오지 못했어요"));
}

function saContext(d) {
  const sig = d.signal;
  if (!sig?.ranking?.length) return null;
  const rows = saRanked(d).slice(0, 20);
  const ctx = SA.ctx && SA.ctx.decision === sig.decision_date ? SA.ctx : null;
  const loading = SA.ctxState === "loading";
  const head = h("header", {},
    h("h2", {}, `상위 ${rows.length} — 무슨 회사·최근 뉴스`),
    h("span", { class: "sub" }, ctx
      ? `${saWhen(ctx.window.start_kst)}(이틀 전 종가) 뒤 기사 · ${ctx.source}${ctx.fetched_at ? ` · ${saHM(ctx.fetched_at)} 받음` : ""}`
      : "결정 직전 이틀 동안의 기사와 업종 흐름"),
    h("div", { class: "right" },
      h("button", { class: "btn", type: "button", disabled: loading || null, onclick: () => saLoadContext(true) },
        loading ? "받는 중…" : "↻ 뉴스")));
  if (!ctx) {
    return h("section", { class: "card sa-ctx", id: "sa-ctx" }, head,
      SA.ctxState === "error"
        ? h("p", { class: "sa-error", role: "alert" }, `불러오기 실패: ${SA.ctxError}`)
        : h("p", { class: "sa-empty", role: "status" }, "회사 설명과 최근 뉴스를 불러오고 있어요…"));
  }
  const byT = saProfiles(d);
  const picks = new Set(sig.picks.map((p) => p.ticker));
  return h("section", { class: "card sa-ctx", id: "sa-ctx" }, head,
    ctx.note && h("p", { class: "sa-ctx-note" }, ctx.note),
    ctx.flow?.length > 0 && h("div", { class: "sa-flow" },
      h("b", {}, "업종 동반"),
      ctx.flow.map((f) => h("span", { class: "sa-flow-chip", title: f.tickers.join(", ") },
        `${f.group} ${f.tickers.length}`, h("small", { class: "mono" }, f.tickers.join("·"))))),
    h("ol", { class: "sa-ctx-list" }, rows.map((r) => saCtxItem(r, byT[r.ticker], picks.has(r.ticker)))),
    h("p", { class: "sa-swap-foot muted" },
      "꼬리표는 영어 제목을 낱말 규칙으로 나눈 참고용이에요(번역 아님). 오른 이유를 확정하지 않으며 순위·기록에는 쓰지 않아요. ",
      "티커만 겹친 다른 회사 기사는 회사 이름으로 걸렀어요.",
      ctx.missing_profiles?.length ? ` 설명 미등록: ${ctx.missing_profiles.join(", ")}.` : ""));
}

/* ------------------------------------------------------------- 4. 가속 순위 */
function saRankRows(rows, picks, profs = {}) {
  return rows.map((r) => {
    const prof = profs[r.ticker];
    const dv = saDV(r.dv20_musd);
    return h("tr", { class: picks.has(r.ticker) ? "sa-top" : null },
    h("td", { class: "num" }, String(r.rank)),
    h("td", {}, h("b", { class: "mono" }, r.ticker)),
    h("td", { class: "sa-subcell", title: [prof?.name, prof?.desc, dv && `20일 거래대금 ${dv}/일`].filter(Boolean).join(" · ") || null },
      prof?.desc || (r.sub ? `반도체 · ${r.sub}` : (dv || "—"))),
    h("td", { class: "r mono" }, h("b", {}, saNum(r.s2))),
    h("td", { class: `r mono ${cls(r.s_recent)}` }, saNum(r.s_recent)),
    h("td", { class: `r mono ${cls(r.s_prior)}` }, saNum(r.s_prior)),
    h("td", { class: `r mono ${cls(r.rel2d)}` }, pct(r.rel2d)),
    h("td", { class: `r mono ${cls(r.ret2d)}` }, pct(r.ret2d)));
  });
}
const SA_RANK_HEAD = [["순위"], ["종목"], ["무슨 회사"], ["가속(S2)", 1], ["최근 2일 기울기", 1], ["앞 2일 기울기", 1], ["2일 상대수익", 1], ["2일 수익", 1]];

function saRanking(d) {
  const sig = d.signal;
  const head = h("header", {},
    h("h2", {}, "가속 순위"),
    h("span", { class: "sub" }, sig ? `${saDay(sig.decision_date)} 종가 기준 · 신호 ${sig.ranking.length}종목` : "신호를 기다리는 중"),
    h("div", { class: "right" }, h("span", { class: "sa-formula" }, "가속 = 최근 2일 기울기 − 앞 2일 기울기")));
  if (!sig || !sig.ranking.length) {
    return h("section", { class: "card sa-rank-card" }, head, h("p", { class: "sa-empty" }, "계산된 순위가 없어요."));
  }
  const picks = new Set(sig.picks.map((p) => p.ticker));
  const profs = saProfiles(d);
  const rows = [...sig.ranking].sort((a, b) => a.rank - b.rank);
  const top = rows.slice(0, 10), rest = rows.slice(10);
  const missing = sig.missing || [];
  return h("section", { class: "card sa-rank-card", id: "sa-rank" },
    head,
    h("div", { class: "sa-rank-table" }, table(SA_RANK_HEAD, saRankRows(top, picks, profs))),
    rest.length > 0 && h("details", {
      class: "sa-more", open: SA.open.more,
      ontoggle: (e) => { SA.open.more = e.currentTarget.open; },
    },
      h("summary", {}, `나머지 ${rest.length}종목 보기`),
      h("div", { class: "sa-rank-table" }, table(SA_RANK_HEAD, saRankRows(rest, picks, profs)))),
    missing.length > 0 && h("p", { class: "sa-missing" },
      h("b", {}, `신호 없음 ${missing.length}종목`),
      " — 최근 4일 중 빠진 자료가 있어 계산하지 않았어요: ",
      h("span", { class: "mono" }, missing.join(", "))));
}

/* ------------------------------------------------------------- 5. 연구 근거 */
function saDrawMonthly() {
  const host = $("#sa-monthly");
  const rows = SA.data?.research?.monthly || [];
  if (!host) return;
  if (!rows.length) { mount(host, h("p", { class: "sa-empty" }, "월별 자료가 없어요.")); return; }
  host.replaceChildren();
  const W = Math.max(260, host.clientWidth || 480);
  const H = 178;
  const vals = rows.map((r) => r.excess_pp ?? 0);
  const hi = Math.max(0, ...vals), lo = Math.min(0, ...vals);
  const m = { l: 8, r: 8, t: 20, b: lo < 0 ? 40 : 24 }; // 음수 막대 아래 값 글자 자리
  const span = hi - lo || 1;
  const ys = (v) => m.t + ((hi - v) / span) * (H - m.t - m.b);
  const slot = (W - m.l - m.r) / rows.length;
  const bw = Math.min(46, slot * 0.62);
  const root = svg("svg", {
    viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": `${SA.data?.research?.monthly_label || "월별 차이"}: ` + rows.map((r) => `${+r.month.slice(5)}월 ${saPP(r.excess_pp)}`).join(", "),
  }, host);
  const [nameA, nameB] = SA.data?.research?.monthly_names || ["가속 상위 3", "평균"];
  const text = (attrs, value) => { const t = svg("text", attrs, root); t.textContent = value; return t; };
  rows.forEach((r, i) => {
    const v = r.excess_pp ?? 0;
    const x = m.l + slot * i + (slot - bw) / 2;
    const y0 = ys(0), y1 = ys(v);
    const bar = svg("rect", {
      class: `sa-bar ${v >= 0 ? "pos" : "neg"}`, x: x.toFixed(1), y: Math.min(y0, y1).toFixed(1),
      width: bw.toFixed(1), height: Math.max(1, Math.abs(y1 - y0)).toFixed(1), rx: 3,
    }, root);
    const tip = svg("title", {}, bar);
    tip.textContent = `${r.month} · ${nameA} ${saPctPts(r.rep_cum)} · ${nameB} ${saPctPts(r.ew_cum)} · 차이 ${saPP(r.excess_pp)}`;
    const cx = x + bw / 2;
    text({ class: `sa-bar-val ${v >= 0 ? "pos" : "neg"}`, x: cx, y: v >= 0 ? y1 - 5 : y1 + 13, "text-anchor": "middle" },
      `${saSign(v)}${Math.abs(v).toFixed(slot < 44 ? 0 : 1)}`);
    text({ class: "sa-bar-month", x: cx, y: H - 7, "text-anchor": "middle" }, `${+r.month.slice(5)}월`);
  });
  svg("line", { class: "sa-zero", x1: m.l, x2: W - m.r, y1: ys(0), y2: ys(0) }, root);
}

function saResearch(d) {
  const r = d.research || {};
  const head = Object.entries(r.headline_pp || {});
  return h("section", { class: "card sa-research" },
    h("header", {},
      h("div", { class: "title-group" },
        h("h2", {}, "연구 근거"),
        r.verdict && h("span", { class: "status-pill is-accent" }, r.verdict)),
      h("span", { class: "sub" }, `백테스트 · 비용 0% · ${r.headline_label || "같은 시가의 51종목 평균 대비"}`)),
    h("div", { class: "sa-research-grid" },
      h("div", {},
        h("div", { class: "eyebrow" }, r.headline_label || "구간별 평균 대비 차이"),
        h("dl", { class: "sa-headline" }, head.map(([k, v]) => h("div", {},
          h("dt", {}, saRange(k), k.startsWith("2025") ? h("small", {}, " 보조 확인") : null),
          h("dd", { class: `mono ${cls(v)}` }, saPP(v)))))),
      h("div", { class: "sa-monthly-box" },
        h("div", { class: "eyebrow" }, r.monthly_label || "2026 월별 차이(%p)"),
        h("div", { class: "sa-monthly", id: "sa-monthly" }))),
    r.report && h("p", { class: "sa-report" }, "보고서 ", h("span", { class: "mono" }, r.report)));
}

/* ------------------------------------------------------------ 6. 계산 방법 */
function saNotes(d) {
  const need = d.paper?.summary?.review_at ?? d.rule?.review_at ?? 40;
  const n100 = d.rule?.key === "n100";
  const universe = saUni(d);
  return h("details", {
    class: "notes-panel", open: SA.open.notes,
    ontoggle: (e) => { SA.open.notes = e.currentTarget.open; },
  },
    h("summary", {}, "계산 방법 · 주의 자세히 보기"),
    h("ul", {},
      n100 && h("li", {}, "후보: 판단일마다 나스닥 상장 보통주(ETF·워런트·우선주 등 제외) 중 최근 5거래일 모두 거래가 있고 그날 종가가 $5 이상인 종목을 20거래일 거래대금 중앙값 순으로 100개 골라요. 그래서 반도체가 아닌 종목도 들어와요."),
      h("li", {}, `계산: 60분봉마다 종목 수익에서 ${universe} 평균 수익을 뺀 상대강도선을 그리고, 그 기울기를 재요. 최근 2일 기울기 − 앞 2일 기울기 = 가속이에요. 가속이 가장 큰 3종목을 골라요(같으면 최근 2일 상대수익이 큰 순). 평균은 모든 종목에 같은 값이라 순위는 종목 자신의 가속으로 정해져요.`),
      h("li", {}, "매매 시점: t일 종가로 판단 → t+1일 정규장 시가에 사고 → t+2일 시가에 팔아요. 세 종목을 같은 금액(1/3씩)으로 계산하고 비용은 0%로 채점해요."),
      h("li", {}, `채점: 같은 시가에 ${universe}종목을 고르게 산 평균과 비교해요. ${need}건이 쌓였을 때 누적 차이가 0보다 크면 유지, 0 이하면 재검토해요.`),
      n100 && h("li", {}, "비교 기록: 같은 개장 전 순위로 상위 1·5종목도 채점하고, 이전 방법(반도체 51 상위 3)도 따로 잠가 이어 기록해요. 몇 종목을 살지는 이 기록이 쌓인 뒤 다시 정해요."),
      h("li", {}, "매도일 시가가 없는 종목(거래 정지·상장 폐지 등)은 매도일 장 마감 뒤 10시 이후 첫 거래 가격, 그것도 없으면 전날 마지막 종가로 팔아 채점하고 ‘대체 매도가’로 표시해요."),
      h("li", {}, "자동 기록: Windows 예약 실행(07:00·12:00·18:00·22:00·23:30, 하루 다섯 번)이 그날 3종목을 기록하는데, 미국장 개장 전에 적힌 기록만 잠가서 성적에 넣어요. 개장 뒤에야 적혔으면 ‘개장 전에 기록 못 함’으로 표시하고 빼요."),
      n100
        ? h("li", {}, "주의: 11월 이후 반도체 51보다 많이 벌었지만(+29.9%p) 가장 좋은 사흘을 빼면 +1.7%p만 남았고, 7~9월에는 반도체 51에 졌어요(−31.9%p). 반도체가 빠지는 날 앞서는 성격이라 반도체가 다시 오르면 뒤질 수 있어요.")
        : h("li", {}, "주의: 시가 대신 10:00에 사면 5~6월 성과가 −14.2%p로 뒤집혔고, 프리장에 미리 사면 시가보다 나빴어요(2026 −16.2%p). 그래서 정규장 시가 매수로만 기록해요."),
      h("li", {}, n100
        ? "연구 판정은 ‘확대 이득 없음 — 관찰 후보’였고, 2026-12-19 사용자 결정으로 공식 방법이 되었어요. 앞으로의 종이 기록으로 확인해요."
        : "연구 판정은 ‘관찰 후보 — 종이 기록’이에요. 사후에 찾은 규칙이고, 성과가 5월에 몰렸으며 1일·3일 창은 해마다 부호가 바뀌었어요."),
      h("li", {}, "7종목 주문 규칙은 바꾸지 않아요. 참고 도구이며 매수 수량이나 비중은 정하지 않아요.")));
}

/* ------------------------------------------------------------------ render */
function saDrawCharts() {
  saDrawCurve();
  saDrawMonthly();
}

function saRender() {
  const d = SA.data, root = $("#semi-view");
  if (!d || !root) return;
  const rule = d.rule || {};
  const sig = d.signal;
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));

  mount(root,
    h("section", { class: "page-heading" },
      h("div", { class: "page-heading-art" },
        h("div", {},
          h("h1", {}, rule.key === "n100" ? "나스닥 가속" : "반도체 가속"),
          h("p", {}, `${rule.name || "반도체 2일 가속 상위 3"} · 최근 이틀 ${saUni(d)} 안에서 강해진 종목 · ${rule.start ? `${md(rule.start)}부터 ` : ""}종이 기록`))),
      h("div", { class: "page-meta" },
        h("div", { class: "chips", "aria-label": "자료 기준" },
          chip("판단 종가", sig ? md(sig.decision_date) : "—"),
          chip("갱신", saWhen(d.generated_at)),
          rule.code && chip("규칙", rule.code)),
        h("span", { class: "status-pill" }, "참고·관찰 전용"),
        h("button", { class: "btn", id: "sa-refresh", type: "button", onclick: () => saLoad(true) }, "↻ 다시 계산"))),

    d.issue && h("div", { class: "banner sa-issue", role: "alert" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", {}, d.issue)),

    h("div", { class: "sa-top-row" }, saHero(d), saTransition(d)),
    rule.key === "n100" && accelMarket.brief(sig),
    saContext(d),
    saPaper(d),
    saCompare(d),
    saRanking(d),
    saResearch(d),
    saNotes(d));
  saDrawCharts();
}

window.addEventListener("desk:tab", (e) => {
  if (e.detail !== "semi") return;
  if (SA.data) saDrawCharts(); // 숨겨진 동안 바뀐 폭으로 다시 그림
  saLoad();
});

let saResizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(saResizeTimer);
  saResizeTimer = setTimeout(() => { if (document.body.dataset.tab === "semi" && SA.data) saDrawCharts(); }, 150);
});

/* 탭을 열어 둔 동안 5분마다 다시 읽어 개장 전 잠금·채점 상태를 따라간다(서버 캐시를 읽을 뿐 다시 받지 않는다). */
setInterval(() => {
  if (document.body.dataset.tab === "semi" && !document.hidden && SA.data) saLoad();
}, 5 * 60 * 1000);
