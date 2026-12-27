"use strict";
/* 야간 데스크 — renders /api/state. No dependencies. All DOM is built with h()/svg(), so
   text (journal notes, fund names, tickers) is always set as text, never parsed as HTML.
   Charts are hand-built SVG: hover crosshair, keyboard stepping, end labels, table twin. */

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
let S = null;
let priceTicker = null;
let offline = false;
let accountSource = "auto"; // "auto" | "real" | "sim"
let accountCur = "krw";     // "krw" | "usd"
let simSeedKrw = 70_000_000;
let riskDrawerOpen = false;
const tableMode = { account: false };
const tabScroll = new Map();
const navObservers = new WeakMap();
const capPct = (key) => (S && S.rule && S.rule[key] != null ? `${Math.round(S.rule[key] * 100)}%` : "—");

const STACK_COLORS = [
  "#9085e9", "#199e70", "#f0b429", "#d95926", "#6aa7f0", "#e276a4", "#55b8b8", "#a8a396",
];
const SEED_PRESETS = [
  [35_000_000, "3,500만 원 (총액)"],
  [70_000_000, "7,000만 원 (총액)"],
  [140_000_000, "1억 4,000만 원 (총액)"],
  [10_000_000, "1,000만 원 (총액)"],
  [30_000_000, "3,000만 원 (총액)"],
  [50_000_000, "5,000만 원 (총액)"],
  [100_000_000, "1억 원 (총액)"],
];

try {
  const savedSeed = Number(localStorage.getItem("desk-sim-seed-krw-v2"));
  if (Number.isFinite(savedSeed) && savedSeed >= 100_000) simSeedKrw = savedSeed;
} catch (_) { /* storage unavailable */ }

/* ------------------------------------------------------------------ dom */
function h(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "data") Object.assign(n.dataset, v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  append(n, kids);
  return n;
}
function append(n, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false || kid === "") continue;
    n.append(kid instanceof Node ? kid : String(kid));
  }
}
const mount = (root, ...kids) => { if (!root) return; root.replaceChildren(); append(root, kids); };
const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}
const swatch = (color, style = "") => h("i", { class: "swatch", style: `background:${color};${style}` });

/* Minimalist inline SVG icons (16x16) */
function icon(name) {
  const s = svg("svg", { class: "ico-svg", viewBox: "0 0 16 16", fill: "none", "aria-hidden": "true" });
  const p = (d, extra = {}) => svg("path", { d, stroke: "currentColor", "stroke-width": "1.6", "stroke-linecap": "round", "stroke-linejoin": "round", ...extra }, s);
  if (name === "shield") p("M8 1.6L13.2 3.5V7.5C13.2 10.8 11 13.1 8 14.4C5 13.1 2.8 10.8 2.8 7.5V3.5L8 1.6Z");
  else if (name === "bolt") p("M9 1.8L3.6 8.8H8L7 14.2L12.4 7.2H8L9 1.8Z");
  else if (name === "check") {
    svg("circle", { cx: "8", cy: "8", r: "6.2", stroke: "currentColor", "stroke-width": "1.5" }, s);
    p("M5.3 8.1L7.1 9.9L10.8 6.2");
  } else if (name === "alert") {
    p("M8 2.2L14 13.2H2L8 2.2Z");
    p("M8 6.2V9.3");
    svg("circle", { cx: "8", cy: "11.3", r: "0.75", fill: "currentColor" }, s);
  } else if (name === "clock") {
    svg("circle", { cx: "8", cy: "8", r: "6.2", stroke: "currentColor", "stroke-width": "1.5" }, s);
    p("M8 4.8V8.2L10.4 9.6");
  }
  return s;
}

function sectionNav(label, items) {
  const nav = h("nav", { class: "section-nav", "aria-label": label }, items.map(([id, text], idx) =>
    h("button", { type: "button", "data-jump": id, class: idx === 0 ? "is-active" : null }, text)));
  requestAnimationFrame(() => bindSectionSpy(nav));
  return nav;
}

function bindSectionSpy(nav) {
  if (!nav || typeof IntersectionObserver === "undefined") return;
  const prev = navObservers.get(nav);
  if (prev) prev.disconnect();
  const btns = $$("button[data-jump]", nav);
  const targets = btns.map((b) => document.getElementById(b.dataset.jump)).filter(Boolean);
  if (!targets.length) return;
  const activate = (id) => {
    for (const b of btns) b.classList.toggle("is-active", b.dataset.jump === id);
  };
  const io = new IntersectionObserver((entries) => {
    const visible = entries.filter((e) => e.isIntersecting)
      .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if (visible.length) activate(visible[0].target.id);
  }, { rootMargin: "-18% 0px -68% 0px", threshold: 0 });
  targets.forEach((el) => io.observe(el));
  navObservers.set(nav, io);
}

function jumpTo(id) {
  document.getElementById(id)?.scrollIntoView({
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "start",
  });
}

function openTickerChart(tk) {
  if (!S || !S.series || !S.series[tk]) return;
  priceTicker = tk;
  if (location.hash !== "#records") {
    location.hash = "#records";
    showTab();
  } else {
    renderPrice();
  }
  setTimeout(() => jumpTo("price"), 60);
}

/* ------------------------------------------------------------------ format */
const nf = (v, d) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = (v, d = 2) => (v == null ? "—" : (v < 0 ? "−$" : "$") + nf(Math.abs(v), d));
const krw = (v) => (v == null ? "—" : Math.round(v).toLocaleString("ko-KR") + "원");
const krwSigned = (v) => (v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.round(Math.abs(v)).toLocaleString("ko-KR") + "원");
const krwShort = (v) => {
  if (v == null) return "—";
  const a = Math.abs(v), s = v < 0 ? "−" : "";
  if (a >= 1e8) return s + (a / 1e8).toFixed(a >= 1e9 ? 1 : 2) + "억";
  if (a >= 1e4) return s + Math.round(a / 1e4).toLocaleString("ko-KR") + "만";
  return s + Math.round(a).toLocaleString("ko-KR");
};
const pct = (v, d = 1) => (v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(d) + "%");
const pctAbs = (v, d = 1) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
const qtyFmt = (v) => (v == null ? "—" : v >= 100 ? nf(v, 1) : String(+Number(v).toFixed(2)));
const md = (s) => { if (!s) return "—"; const [, m, d] = s.split("-"); return `${+m}/${+d}`; };
const cls = (v) => (v == null || v === 0 ? "" : v > 0 ? "up" : "down");
const arw = (v) => (v == null || v === 0 ? "" : v > 0 ? "▲ " : "▼ ");
const hhmm = (s) => (s || "").split(" ").pop();

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 3200);
}

/* ----------------------------------------------------------- friendly copy */
function friendlyReason(text) {
  if (!text) return "";
  return text
    .replace("60일 잔차 모멘텀", "60일 강세 점수")
    .replace("월말 재무·추세 조건 통과 · 상대거래량", "재무·추세 통과 · 거래량")
    .replace("월초 한 자리 1/7", "균등 1/7")
    .replace("수익률 순위에 없음 · 다음 재조정일에 다시 판단합니다", "순위 밖 · 다음 교체 때 재판단")
    .replace("다른 종목의 상한 초과분을 배분받아", "한도 초과분 배분")
    .replace("상한 적용:", "한도 적용:");
}

function friendlyWarning(text) {
  if (!text) return "";
  return text
    .replace("‘자료 갱신’을 눌러 주세요.", "‘펀드 받기’를 눌러 주세요.")
    .replace("이달 월초에 고정한 FINVIZ 명단이 없습니다.", "이달 방어 종목 명단이 아직 없어요.")
    .replace("아직 없습니다.", "아직 없어요.")
    .replace("없습니다.", "없어요.")
    .replace("아직 반영되지 않았습니다.", "아직 들어오지 않았어요.")
    .replace("전일 종가로 계산했습니다.", "어제 종가로 계산했어요.")
    .replace("확인할 수 없습니다.", "확인하기 어려워요.")
    .replace("산출을 보류합니다.", "계산을 잠시 멈췄어요.")
    .replace("신호를 계산합니다.", "신호를 계산해요.")
    .replace("종목이 있습니다.", "종목이 있어요.")
    .replace("먼저 기록하세요.", "먼저 적어 주세요.")
    .replace("실행 중입니다. 끝나면 새 자료로 다시 계산합니다.", "받는 중이에요. 끝나면 자동 반영돼요.")
    .replace("순위·계산에서 빠졌습니다(몇 분 뒤 한 번 더 받아 봅니다):", "잠시 제외됐어요:")
    .replace("직전 가격으로 채웠습니다:", "직전 종가로 채웠어요:");
}

function friendlySwitchReason(reason) {
  const map = {
    "100일선 회복 · 주간 전략으로 복귀": "SOXX 100일선 회복 → 주간 7종목 복귀",
    "주간 전략 정기 교체": "주간 정기 교체일",
    "주간 전략 보유": "기존 종목 유지",
    "100일선 이탈 · 월초 FINVIZ로 전환": "SOXX 100일선 이탈 → 하락장 방어 전환",
    "월 첫 거래일 · FINVIZ 명단 갱신": "새 달 방어 종목 교체일",
    "월초 FINVIZ 보유": "이달 방어 종목 유지",
  };
  return map[reason] || friendlyWarning(reason) || "";
}

/* ----------------------------------------------------- active account view */
function hasRealBook() {
  return Boolean(S && (S.account.positions.length > 0 || S.account.funded));
}

function useSimView() {
  if (!S || !S.sim_account) return false;
  if (accountSource === "real" && hasRealBook()) return false;
  if (accountSource === "sim") return true;
  return !hasRealBook();
}

function activePortfolio() {
  if (!useSimView()) {
    const a = S.account, fx = S.fx;
    const pnlUsd = a.unrealized + a.realized;
    return {
      isSim: false,
      badge: "실제 계좌",
      equityKrw: a.equity * fx,
      equityUsd: a.equity,
      cashUsd: a.cash,
      marketUsd: a.market_value,
      pnlKrw: pnlUsd * fx,
      pnlUsd,
      pnlPct: a.contributed > 0 ? pnlUsd / a.contributed : null,
      pnlUsdPct: a.contributed > 0 ? pnlUsd / a.contributed : null,
      realizedUsd: a.realized,
      unrealizedUsd: a.unrealized,
      etfReturnKrw: null,
      vsEtfKrw: null,
      ddNowKrw: null,
      mddKrw: null,
      seedKrw: a.contributed > 0 ? a.contributed * fx : null,
      seedUsd: a.contributed > 0 ? a.contributed : null,
      positions: a.positions.map((p) => ({
        ...p,
        name: "",
        value_krw: p.value != null ? p.value * fx : null,
      })),
      trips: a.trips || [],
      history: a.history,
      paused: false,
      pauseReason: null,
      referenceTargets: [],
      referenceCash: 0,
    };
  }
  const sim = S.sim_account;
  const scale = simSeedKrw / (sim.seed_krw || 70_000_000);
  const hs = sim.history || { dates: [], usd: [], krw: [], etf_krw: [] };
  return {
    isSim: true,
    badge: `${md(sim.start_date)}~ 가정`,
    startDate: sim.start_date,
    equityKrw: sim.equity_krw * scale,
    equityUsd: sim.equity * scale,
    cashUsd: sim.cash * scale,
    marketUsd: sim.market_value * scale,
    pnlKrw: sim.pnl_krw * scale,
    pnlUsd: sim.pnl_usd * scale,
    pnlPct: sim.pnl_krw_pct,
    pnlUsdPct: sim.pnl_usd_pct,
    realizedUsd: sim.realized * scale,
    unrealizedUsd: sim.unrealized * scale,
    etfReturnKrw: sim.etf_return_krw,
    vsEtfKrw: sim.vs_etf_krw,
    ddNowKrw: sim.dd_now_krw,
    mddKrw: sim.mdd_krw,
    seedKrw: simSeedKrw,
    seedUsd: sim.seed_usd * scale,
    positions: (sim.positions || []).map((p) => ({
      ...p,
      qty: p.qty * scale,
      value: p.value * scale,
      value_krw: p.value_krw * scale,
      cost: p.cost * scale,
      pnl: p.pnl * scale,
    })),
    trips: [],
    history: {
      dates: hs.dates,
      usd: hs.usd.map((v) => (v == null ? null : v * scale)),
      krw: hs.krw.map((v) => (v == null ? null : v * scale)),
      etf_krw: (hs.etf_krw || []).map((v) => (v == null ? null : v * scale)),
    },
    paused: Boolean(sim.paused),
    pauseReason: sim.pause_reason,
    mode: sim.mode,
    basketMonth: sim.basket_month,
    referenceTargets: sim.reference_targets || [],
    referenceCash: sim.reference_cash_target || 0,
  };
}

function setSimSeed(val) {
  if (!Number.isFinite(val) || val < 100_000) return;
  simSeedKrw = Math.round(val);
  try { localStorage.setItem("desk-sim-seed-krw-v2", String(simSeedKrw)); } catch (_) { /* ignore */ }
  renderAccountViews();
}

/* --------------------------------------------------------------------- api */
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  } catch (_) {
    setOffline(true);
    throw new Error("서버와 연결이 끊어졌어요. ‘야간데스크.cmd’를 다시 실행해 주세요.");
  }
  setOffline(false);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
function setOffline(on) {
  if (on === offline) return;
  offline = on;
  $("#offline").hidden = !on;
  if (on) {
    const retry = setInterval(async () => {
      try { await fetch("/api/ping"); } catch (_) { return; }
      clearInterval(retry);
      setOffline(false);
      load();
    }, 5000);
  }
}
function setLoading(on) {
  $$(".desk-panel").forEach((el) => el.classList.toggle("loading", on));
}
async function load(kind) {
  setLoading(true);
  const slow = S ? null : setTimeout(() => mount($("#warnings"), h("div", { class: "banner" },
    h("span", { class: "ico", "aria-hidden": "true" }, "…"),
    h("span", null, "시세와 전략 신호를 불러오고 있어요. 잠시만 기다려 주세요."))), 1200);
  try {
    S = kind === "refresh" ? await api("/api/refresh", { method: "POST", body: "{}" }) : await api("/api/state");
    render();
    if (kind === "refresh") toast("최신 시세를 불러왔어요");
  } catch (e) {
    if (!offline) toast("불러오기 실패: " + e.message);
  } finally {
    clearTimeout(slow);
    if (!S) mount($("#warnings"));
    setLoading(false);
  }
}
async function post(path, body) {
  setLoading(true);
  try { return await api(path, { method: "POST", body: JSON.stringify(body || {}) }); }
  finally { setLoading(false); }
}

/* ------------------------------------------------------------------ render */
function renderAccountViews() {
  renderAccountControls();
  renderTiles();
  renderTicket();
  renderDailyExits();
  renderAccount();
  renderAlloc();
  renderPositions();
}

function render() {
  renderChips();
  renderWarnings();
  renderRisk();
  renderAccountViews();
  renderJournal();
  renderPrice();
  renderRank();
  renderFinvizLab();
  renderNotes();
  bindSectionSpy($("#records-nav"));
  bindSectionSpy($("#lab-nav"));
  document.dispatchEvent(new CustomEvent("desk:state"));
}

function renderChips() {
  const st = S.status, ses = S.session;
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));
  mount($("#chips"),
    chip("미국장", `${ses.label} ${hhmm(ses.open_kst)}`),
    chip("종가", md(st.last_close)),
    chip("환율", `${nf(S.fx, 0)}원`));
}

function renderAccountControls() {
  const host = $("#acct-controls");
  const isSim = useSimView();
  const realExists = hasRealBook();
  const nodes = [];

  if (realExists && S.sim_account) {
    nodes.push(h("div", { class: "seg-mini", role: "group", "aria-label": "계좌 보기 기준" },
      h("button", {
        type: "button", class: !isSim ? "on" : null,
        onclick: () => { accountSource = "real"; renderAccountViews(); },
      }, "실제 계좌"),
      h("button", {
        type: "button", class: isSim ? "on" : null,
        onclick: () => { accountSource = "sim"; renderAccountViews(); },
      }, "11/1~ 가정")));
  }

  if (isSim && S.sim_account) {
    const presetMatch = SEED_PRESETS.some(([v]) => v === simSeedKrw);
    const select = h("select", {
      "aria-label": "가상 투자 원금 선택",
      onchange: (e) => {
        if (e.target.value === "custom") {
          const entered = prompt("11월 1일 시작 투자금을 만원 단위로 입력해 주세요 (예: 2500 = 2,500만 원)", String(Math.round(simSeedKrw / 10000)));
          const num = Number(String(entered || "").replace(/[^0-9.]/g, ""));
          if (num >= 10) setSimSeed(num * 10000);
          else renderAccountControls();
          return;
        }
        setSimSeed(Number(e.target.value));
      },
    },
      SEED_PRESETS.map(([v, label]) => h("option", { value: String(v), selected: v === simSeedKrw }, label)),
      !presetMatch ? h("option", { value: String(simSeedKrw), selected: true }, krwShort(simSeedKrw) + "원") : null,
      h("option", { value: "custom" }, "직접 입력…"));

    nodes.push(h("label", { class: "seed-picker", title: "11월 1일부터 전략대로 투자했다고 가정한 시작 원금" },
      h("span", { class: "seed-lbl" }, `${md(S.sim_account.start_date)}~ 가정`),
      select));
  }

  mount(host, nodes);
}

function renderWarnings() {
  mount($("#warnings"), S.status.warnings.map((w) =>
    h("div", { class: "banner" }, h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", null, friendlyWarning(w)))));
}

/* ----------------------------------------------------------- mode helpers */
function modeMeta(route, pf) {
  const soxxClose = route?.close;
  const soxxSma = route?.sma100;
  const gap = (soxxClose && soxxSma) ? (soxxClose / soxxSma - 1) : null;
  const below = gap != null && gap < 0;

  if (route?.mode === "desk") {
    return {
      key: "desk",
      title: "주간 7종목 모드",
      short: "공격 · 주간 7종목",
      pillCls: "status-pill is-ok",
      img: "/static/img/mode-attack.svg",
      imgAlt: "상승장 주간 7종목 공격 모드 일러스트",
      ico: "bolt",
      summary: "SOXX가 100일선 위 · TIME 강세 7종목 투자",
      gap,
    };
  }
  if (route?.mode === "daily") {
    const current = route.daily.allocation;
    return {
      key: "daily", title: current ? "5종목 추적 · 4종목 동일비중" : "매일 점검 · 결합 5종목",
      short: current ? "방어 · 4종목 동일비중" : "방어 · 매일 결합 5", pillCls: "status-pill is-accent",
      img: "/static/img/mode-defense.svg", imgAlt: "방어 모드", ico: "shield",
      summary: current
        ? (route.order_due ? "명단 교체일 · 상위 4종목에 각 25%" : "명단 유지 · 보유분의 익절가만 갱신")
        : "SOXX 100일선 아래 · " + (route.order_due ? "명단 교체 후 익절가 확인" : "보유분 익절가 갱신"),
      gap,
    };
  }
  if (route?.mode === "finviz" || (below && pf?.mode === "finviz" && !route?.source)) {
    const paused = route?.mode === "blocked";
    return {
      key: "finviz",
      title: "하락장 방어 모드",
      short: "방어 · 월간 방어주",
      pillCls: "status-pill is-accent",
      img: "/static/img/mode-defense.svg",
      imgAlt: "하락장 방어 모드 방패 일러스트",
      ico: "shield",
      summary: paused
        ? "SOXX가 100일선 아래 · 방어 종목 7선 유지 중"
        : "SOXX가 100일선 아래 · 재무 우량 방어 종목 7선",
      gap,
      paused,
    };
  }
  return {
    key: "wait",
    title: "신호 확인 중",
    short: "확인 중",
    pillCls: "status-pill is-warn",
    img: "/static/img/mode-wait.svg",
    imgAlt: "야간 데스크 확인 대기 일러스트",
    ico: "clock",
    summary: friendlyWarning(route?.reason) || "최신 종가 확인 대기 중",
    gap,
  };
}

function soxxGauge(route) {
  if (!route || route.close == null || route.sma100 == null) return null;
  const gap = route.close / route.sma100 - 1;
  const clamped = Math.max(-0.30, Math.min(0.30, gap));
  const posPct = 50 + (clamped / 0.30) * 46; // 4% .. 96%
  const up = gap >= 0;
  return h("div", { class: "soxx-gauge", title: `반도체 지수(SOXX) 종가 ${usd(route.close)} vs 100일 평균 ${usd(route.sma100)}` },
    h("div", { class: "soxx-gauge-head" },
      h("span", null, "SOXX ", h("b", null, usd(route.close)), " / 100일선 ", h("b", null, usd(route.sma100))),
      h("span", { class: up ? "ok mono" : "down mono" }, `${pct(gap, 1)} ${up ? "위" : "아래"}`)),
    h("div", { class: "soxx-track", role: "img", "aria-label": `SOXX 100일 평균 대비 ${pct(gap, 1)}` },
      h("span", { class: "soxx-mid", title: "100일 평균 (전환 기준선)" }),
      h("span", { class: `soxx-pin ${up ? "is-up" : "is-down"}`, style: `left:${posPct.toFixed(1)}%` })));
}

/* ------------------------------------------------------------------ tiles */
function renderTiles() {
  const pf = activePortfolio();
  const hasBook = pf.isSim || pf.positions.length > 0 || S.account.funded;
  const alertCount = S.risk.length;

  const valFoot = hasBook
    ? [
        h("span", { class: "mono" }, usd(pf.equityUsd, 0)),
        pf.cashUsd > 1 ? h("span", { class: "muted" }, `· 현금 ${usd(pf.cashUsd, 0)}`) : h("span", { class: "muted" }, `· ${pf.positions.length}종목`),
      ]
    : "매매 기록 입력 전";

  const pnlFoot = hasBook
    ? [
        pf.isSim && pf.pnlUsdPct != null ? h("span", { class: "muted mono" }, `달러 ${pct(pf.pnlUsdPct, 1)}`) : null,
        pf.vsEtfKrw != null
          ? h("span", { class: `status-pill ${pf.vsEtfKrw >= 0 ? "is-ok" : "is-alert"}` }, `TIME ETF 대비 ${pct(pf.vsEtfKrw, 1)}p`)
          : h("span", { class: "muted" }, `확정 ${usd(pf.realizedUsd, 0)} · 평가 ${usd(pf.unrealizedUsd, 0)}`),
      ]
    : "—";

  const tileCard = (delay, labelNode, badgeNode, valueNode, footNode, extraCls = "") =>
    h("article", { class: `tile ${extraCls}`, style: `animation-delay:${delay}ms` },
      h("div", { class: "tile-head" }, h("div", { class: "label" }, labelNode), badgeNode),
      h("div", { class: "value" }, valueNode),
      h("div", { class: "foot" }, footNode));

  mount($("#tiles"),
    tileCard(20,
      [swatch("var(--s-account)"), "내 계좌 평가액"],
      h("span", { class: "status-pill is-subtle" }, pf.badge),
      hasBook ? krw(pf.equityKrw) : h("span", { class: "muted" }, "—"),
      valFoot),

    tileCard(55,
      "지금까지 총 손익",
      pf.isSim ? h("span", { class: "status-pill is-subtle" }, `원금 ${krwShort(pf.seedKrw)}`) : null,
      hasBook
        ? h("span", { class: cls(pf.pnlKrw) }, arw(pf.pnlKrw) + krwSigned(pf.pnlKrw),
            pf.pnlPct != null ? h("small", { class: cls(pf.pnlPct) }, pct(pf.pnlPct, 1)) : null)
        : h("span", { class: "muted" }, "—"),
      pnlFoot),

    tileCard(90,
      "고점 대비 낙폭",
      pf.isSim ? h("span", { class: "status-pill is-subtle" }, `${md(pf.startDate)}~`) : null,
      pf.ddNowKrw != null
        ? h("span", { class: pf.ddNowKrw < -0.05 ? "down" : "" }, pf.ddNowKrw > -0.0005 ? "고점 부근" : pct(pf.ddNowKrw, 1))
        : h("span", { class: "muted" }, "—"),
      pf.mddKrw != null
        ? [h("span", { class: "muted" }, "기간 최악 "), h("span", { class: "down mono" }, pct(pf.mddKrw, 1)),
           pf.etfReturnKrw != null ? h("span", { class: "muted" }, ` · TIME ETF ${pct(pf.etfReturnKrw, 1)}`) : null]
        : h("span", { class: "muted" }, "종가 기준")),

    tileCard(125,
      [icon(alertCount ? "alert" : "check"), "투자 점검"],
      h("button", {
        type: "button", class: "linkbtn",
        onclick: () => {
          riskDrawerOpen = !riskDrawerOpen;
          $("#risk-rules-panel").hidden = !riskDrawerOpen;
        },
      }, riskDrawerOpen ? "기준 접기" : "기준 보기"),
      h("span", { class: `sm ${alertCount ? "down" : "ok"}` }, alertCount ? `확인 필요 ${alertCount}건` : "이상 없음"),
      h("span", { class: "muted" }, alertCount ? "위 경고를 먼저 확인해 주세요" : "위험 기준 이내 · 평소대로 유지"),
      alertCount ? "is-alert" : ""));
}

/* ------------------------------------------------------------ order ticket */
const targetOf = (tk) => S.targets.find((r) => r.ticker === tk);

function priceLine(r) {
  if (!r || r.price == null) return null;
  const q = r.quote || {};
  const when = q.session ? `${q.session} ${q.time_kst || ""}` : `${md(r.last_close_date)} 종가`;
  return [
    h("b", { class: "mono" }, usd(r.price)), " ", h("span", { class: "muted" }, when),
    r.change != null ? [" · ", h("span", { class: cls(r.change) }, arw(r.change) + pct(r.change, 2))] : null,
  ];
}

function orderLine(a, i, preview = false) {
  const r = targetOf(a.ticker);
  const buy = a.side === "BUY";
  const why = r ? r.reasons.map(friendlyReason).join(" · ") : (a.side === "SELL" ? "목표 제외 · 전량 매도" : "");
  const qty = a.qty != null
    ? [h("div", { class: "big" }, `${qtyFmt(a.qty)}주`), h("div", { class: "small" }, `정수 ${a.whole ?? 0}주 · ${usd(a.amount, 0)}`)]
    : [h("div", { class: "big" }, pctAbs(a.target_weight, 0)), h("div", { class: "small" }, "시세 확인 필요")];
  const fill = () => prefill(a.ticker, a.side, a.qty, a.price);
  return h("div", {
    class: "order" + (preview ? " preview" : ""), style: `animation-delay:${40 + i * 45}ms`,
    ...(preview ? {} : { tabindex: "0", role: "button",
    "aria-label": `${a.ticker} ${buy ? "매수" : "매도"} 입력`, onclick: fill,
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fill(); } } }),
  },
    h("span", { class: `stamp ${buy ? "buy" : "sell"}` }, buy ? "▲ 매수" : "▼ 매도", h("small", null, buy ? "BUY" : "SELL")),
    h("div", null,
      h("div", null, h("span", { class: "o-ticker" }, a.ticker), h("span", { class: "o-name" }, r ? r.name : "")),
      h("div", { class: "o-why" }, why),
      h("div", { class: "o-price" }, priceLine(r), ` · 목표 ${pctAbs(a.target_weight, 0)}`)),
    h("div", { class: "o-qty" }, qty));
}

function renderDailyExits() {
  const host = $("#daily-exits"), route = S.finviz_switch;
  const daily = route?.mode === "daily" ? route.daily : null;
  const explained = Boolean(host.querySelector("details[open]"));
  host.hidden = !daily;
  host.parentElement.classList.toggle("with-exits", !!daily);
  host.parentElement.classList.toggle("review-only", !!daily && !route.order_due);
  if (!daily) return mount(host);
  const pf = activePortfolio();
  const names = daily[pf.isSim ? "simulation" : "journal"];
  const pending = pf.isSim && S.sim_account.pending_since;
  const entries = names.map((r) => {
    const actual = !pending && r.limit != null;
    const example = !pending && !actual && !r.closed && route.order_due;
    const label = pending ? "정산 대기" : r.closed ? "매도 완료" : actual
      ? (pf.isSim ? "가정 평단" : "기록 평단") : example ? "종가 예시" : "미보유";
    return h("tr", { class: actual ? "has-lot" : "" },
      h("th", { scope: "row" }, r.ticker),
      h("td", null, pctAbs(r.volatility, 2)),
      h("td", null, pct(r.rate, 2)),
      h("td", null, h("span", { class: "basis-tag" }, label), " ", usd(actual ? r.basis : example ? r.close : null)),
      h("td", { class: "limit" }, actual ? usd(r.limit) : example ? usd(r.example) : "—"));
  });
  const anyExample = route.order_due && !pending && names.some((r) => !r.closed && !r.basis);
  const rule = daily.rule;
  const hasBasis = !pending && names.some((r) => r.limit != null);
  mount(host,
    h("header", null,
      h("h2", null, "오늘의 익절 기준"),
      h("span", { class: "status-pill is-accent" }, `변동성 ${rule.multiplier}배`),
      h("span", { class: "right sub" }, pf.badge, " · ", md(S.session.date), " 정규장")),
    h("table", { class: "profit-grid", "aria-label": "종목별 변동성과 익절률, 기준 단가 및 지정가" },
      h("thead", null, h("tr", null, ["종목", "변동성", "익절률", "기준 단가", hasBasis ? "익절가" : (anyExample ? "예시 가격" : "익절가")].map(
        (label) => h("th", { scope: "col" }, label)))),
      h("tbody", null, entries)),
    pending ? h("p", { class: "exit-tip" }, pf.pauseReason) :
      h("p", { class: "exit-tip" },
        anyExample ? h("strong", null, "종가 예시는 체결 전 참고용입니다. ") : null,
        route.order_due ? "교체 후 평균 매입단가로 다시 확인하세요. " : "",
        "정규장 당일 지정가로 전량 익절하면 다음 명단 교체까지 현금으로 둡니다. 주문은 직접 내야 하며 체결은 보장되지 않습니다."),
    h("details", { class: "exit-help", open: explained },
      h("summary", null, "변동성이란?  ·  익절가 계산 방법"),
      h("p", null, `직전 ${rule.window}거래일 동안 하루 수익률이 평균에서 얼마나 흔들렸는지 나타내는 표준편차입니다. 오를지 내릴지 알려 주지는 않습니다.`),
      h("p", null, `예를 들어 평균단가가 100달러이고 변동성이 3%라면, 1배 익절가는 103달러입니다. 매일 ${pctAbs(rule.floor, 0)}~${pctAbs(rule.ceiling, 0)} 안에서 새로 정하고 1센트 단위로 올립니다.`),
      daily.allocation ? h("p", null,
        `${md(daily.allocation.session)} 교체일에 선정된 다섯 종목을 결합 순위로 정렬했어요. 다섯째인 ${daily.watch.ticker}는 추적만 합니다. 순서가 바뀌어도 명단이 같으면 교체하지 않습니다.`) : null,
      h("p", null, `${md(route.signal_date)} 종가 기준 · 미국 대형주 ${daily.available}/${daily.universe}개 확인 · ${daily.eligible}개 통과. 하루·3일 상대거래량 순위에 각각 ${rule.rank_offset}을 더한 뒤 두 역수를 합칩니다. 자격을 유지한 기존 종목은 ${rule.retain}위까지 남깁니다.`)));
}

function renderTicket() {
  const ses = S.session, route = S.finviz_switch;
  const pf = activePortfolio();
  const mm = modeMeta(route, pf);
  const blocked = !["desk", "daily", "finviz"].includes(route?.mode);
  const daily = route?.mode === "daily";
  const finviz = route?.mode === "finviz";

  const head = h("div", { class: "t-head" },
    h("div", null,
      h("div", { class: "t-title" }, `${ses.label} 미국장`),
      h("div", { class: "t-meta" },
        "개장 ", h("b", null, hhmm(ses.open_kst)), " (한국시간)",
        !blocked && !finviz && !daily ? [" · 펀드 ", h("b", null, md(S.status.pdf_used))] : null,
        daily ? [" · 기준 종가 ", h("b", null, md(route.signal_date))] :
          ses.next_rebalance ? [" · 다음 교체 ", h("b", null, ses.next_rebalance)] : null)),
    h("span", { class: "flag" }, "SOXX 100일선 전환"));

  const basketTags = (finviz && route.new_targets?.length)
    ? route.new_targets.map((r) => `${r.ticker} ${pctAbs(r.weight, 0)}`)
    : (mm.paused && pf.positions.length ? pf.positions.map((p) => p.ticker) : []);
  if (finviz && route.new_cash_target > 0.005) basketTags.push(`현금 ${pctAbs(route.new_cash_target, 0)}`);

  const hero = h("section", { class: "mode-hero", "aria-label": "현재 전략 모드" },
    h("div", { class: "mode-art" }, h("img", { src: mm.img, alt: mm.imgAlt })),
    h("div", { class: "mode-info" },
      h("div", { class: "mode-top" },
        h("span", { class: "mode-title" }, mm.title),
        h("span", { class: mm.pillCls }, blocked ? "확인 대기" : route?.order_due ? (pf.isSim ? "가정 계좌" : "오늘 주문") : (daily ? "익절만" : "유지 중"))),
      h("p", { class: "mode-sub" }, mm.summary),
      soxxGauge(route),
      daily && route.daily.allocation ? h("div", { class: "rotation", "aria-label": "교체일 기준 배분" },
        h("div", null,
          h("span", null, md(route.daily.allocation.session), " 기준"),
          h("strong", null, route.new_targets.map((r) => r.ticker).join(" · "))),
        h("div", null, h("span", null, "추적만"), h("b", null, route.daily.watch.ticker, " · 0%"))) : null,
      basketTags.length ? h("div", { class: "basket-chips" }, basketTags.map((t) =>
        h("span", { class: "tag" }, t))) : null));

  if (blocked) {
    const statusText = !route
      ? "데스크 서버를 다시 켜 주세요."
      : (mm.paused
        ? (pf.pauseReason || "이달 방어 명단 확인 대기 · 기존 보유 종목 그대로 유지")
        : (friendlyWarning(route.reason) || "시장 자료 확인 중"));
    mount($("#ticket"), head, hero,
      h("div", { class: "rest-box is-warn", role: "status" },
        h("span", { class: "rest-ico", "aria-hidden": "true" }, "!"),
        h("div", null,
          h("strong", null, "오늘은 새 주문 없이 유지해요"),
          h("p", null, statusText))));
    return;
  }

  if (daily && !route.order_due) {
    mount($("#ticket"), head, hero,
      h("div", { class: "rest-box", role: "status" },
        h("span", { class: "rest-ico", "aria-hidden": "true" }, "✓"),
        h("div", null, h("strong", null, "명단 유지 · 보유분만 익절 점검"),
          h("p", null, "전량 익절한 자리는 다음 명단 교체까지 현금으로 둬요. 다음 점검은 ", ses.next_rebalance, "입니다."))));
    return;
  }
  if (route.order_due !== true) {
    mount($("#ticket"), head, hero,
      h("div", { class: "rest-box", role: "status" },
        h("span", { class: "rest-ico", "aria-hidden": "true" }, "✓"),
        h("div", null,
          h("strong", null, "오늘은 주문할 종목이 없어요"),
          h("p", null, ses.next_rebalance
            ? `다음 정기 교체는 ${ses.next_rebalance}이에요 (SOXX 100일선 돌파 시 즉시 전환).`
            : "다음 교체일이나 100일선 전환 때 주문표가 열려요."))));
    return;
  }

  // Order due today
  let orders = S.actions;
  if (pf.isSim && S.sim_account.actions) {
    if (S.sim_account.pending_since) {
      mount($("#ticket"), head, hero, h("div", { class: "rest-box is-warn" }, pf.pauseReason));
      return;
    }
    const scale = simSeedKrw / S.sim_account.seed_krw;
    orders = S.sim_account.actions.map((a) => ({ ...a,
      qty: a.qty == null ? null : a.qty * scale, amount: a.amount == null ? null : a.amount * scale,
      whole: a.qty == null ? null : Math.floor(a.qty * scale + 1e-9),
    }));
  } else if (!hasRealBook()) {
    const budgetUsd = pf.equityUsd || (simSeedKrw / S.fx);
    orders = S.targets.map((r) => {
      const amount = r.weight * budgetUsd;
      const q = r.price ? amount / r.price : null;
      return { ticker: r.ticker, side: "BUY", target_weight: r.weight, price: r.price, qty: q, amount, whole: q ? Math.floor(q) : null };
    });
  }
  const active = orders.filter((a) => a.side !== "HOLD");
  const holds = orders.filter((a) => a.side === "HOLD");
  const removed = active.filter((a) => a.side === "SELL" && !targetOf(a.ticker));
  const folded = pf.isSim && daily && removed.length > 1;
  const body = active.filter((a) => !folded || !removed.includes(a)).map((a, i) => orderLine(a, i, pf.isSim));
  if (folded) {
    body.unshift(h("details", { class: "paper-changes" },
      h("summary", null, `기존 ${removed.length}종목 정리 · 가정 계좌 내역 보기`),
      removed.map((a) => orderLine(a, 0, true))));
  }

  if (!active.length) {
    const unchanged = finviz && !S.targets.length
      ? "이달 방어 조건 종목이 없어 달러 현금을 유지해요."
      : daily ? "조정할 보유분이 없어요. 전량 매도한 자리는 현금으로 남겨요."
      : `목표 비중과 차이가 작아(${pctAbs(S.settings.tolerance, 0)} 이내) 주문하지 않아요.`;
    body.push(h("div", { class: "order", style: "cursor:default" },
      h("span", { class: "stamp hold" }, "— 유지"),
      h("div", { class: "o-why" }, unchanged), h("div")));
  }
  if (holds.length) {
    body.push(h("div", { class: "holds" },
      h("span", { class: "muted", style: "font-size:11.5px;align-self:center" }, "유지"),
      holds.map((a) => h("span", { class: "hold-pill" }, h("b", null, a.ticker), `${pctAbs(a.current_weight, 0)}→${pctAbs(a.target_weight, 0)}`))));
  }
  if (S.cash_target > 0.005) {
    body.push(h("div", { class: "holds" },
      h("span", { class: "muted", style: "font-size:11.5px;align-self:center" }, "현금"),
      h("span", { class: "hold-pill" }, h("b", null, pctAbs(S.cash_target, 0)),
        finviz ? "방어 빈자리 달러 현금" : "한도 초과 잔여 현금")));
  }

  mount($("#ticket"), head, hero,
    h("div", { class: "orders" }, body),
    h("div", { class: "t-foot" },
      h("span", { class: "grow" }, pf.isSim ? "가정 계좌로 계산한 교체 예시입니다. 실제 체결은 매매 기록에 따로 입력하세요."
        : "종목을 누르면 ‘매매 기록·차트’ 입력란에 자동 채워져요.")));
}

function prefill(tk, side, qty, price) {
  const f = $("#jform");
  f.date.value = S.session.date;
  f.type.value = side === "SELL" ? "sell" : "buy";
  f.ticker.value = tk;
  f.qty.value = qty ? (+qty).toFixed(4) : "";
  f.price.value = price ? (+price).toFixed(2) : "";
  syncForm();
  if (location.hash !== "#records") {
    location.hash = "#records";
    showTab();
  }
  setTimeout(() => { jumpTo("journal"); f.qty.focus(); }, 80);
  toast(`${tk} ${side === "SELL" ? "매도" : "매수"} 내역을 채워 넣었어요`);
}

/* ------------------------------------------------------------------- risk */
function friendlyRiskRuleList() {
  return [
    "TIME 7종목 모의가 최근 20거래일 TIME ETF보다 10%p 뒤져도 단기 흔들림이라 유지해요.",
    "내 계좌가 고점 대비 −33.2%(모의 전략 −35.3%) 넘게 빠지면 추가 입금을 멈추고 투자금을 재점검해요.",
    "내 계좌가 최근 20거래일 TIME ETF보다 16.0%p 넘게 뒤지면 체결·규칙을 점검해요.",
    "모의 전략이 최근 120거래일 TIME ETF보다 낮으면 전략 지속 여부를 재평가해요.",
  ];
}

function friendlyAlertText(text) {
  if (!text) return "";
  return text
    .replace("§3.1 전환·60일 잔차·원화 편도 10bp 기준, 2026-11-21 고정", "2026 전환 전략 기준")
    .replace("#774·반도체 60% 기준", "2026 검증 기준")
    .replace("하락했습니다.", "빠졌어요.")
    .replace("벌어졌습니다.", "벌어졌어요.")
    .replace("보류하세요.", "잠시 멈춰 주세요.")
    .replace("점검하세요.", "점검해 보세요.")
    .replace("재평가하세요.", "다시 살펴봐 주세요.")
    .replace("낮습니다.", "낮아요.")
    .replace("유지합니다.", "그대로 유지해요.");
}

function renderRisk() {
  const LV = { warning: ["!", "주의"], serious: ["!!", "경고"], critical: ["×", "위험"] };
  const banner = $("#risk-banner");
  const hasAlerts = S.risk.length > 0;
  banner.hidden = !hasAlerts;
  mount(banner, hasAlerts ? S.risk.map((a) => {
    const [ico, word] = LV[a.level] || LV.warning;
    return h("div", { class: `alert ${a.level}` },
      h("span", { class: "ico", "aria-hidden": "true" }, ico),
      h("div", null,
        h("div", { class: "t" }, `${word} · ${friendlyAlertText(a.title)}`),
        h("div", { class: "b" }, friendlyAlertText(a.body))));
  }) : null);

  mount($("#risk-rule-list"), friendlyRiskRuleList().map((r) => h("li", null, r)));
  $("#risk-rules-panel").hidden = !riskDrawerOpen;
}

/* --------------------------------------------------------------- positions */
function renderPositions() {
  const pf = activePortfolio();
  $("#pos-badge").textContent = pf.badge;
  $("#pos-sub").textContent = pf.positions.length ? `${pf.positions.length}종목 · 종목 클릭 시 차트` : "보유 종목 없음";

  if (!pf.positions.length && !pf.trips.length) {
    mount($("#pos-body"), h("p", { class: "muted", style: "margin:0;font-size:13px" },
      "보유 중인 종목이 없어요."));
    return;
  }

  const rows = pf.positions.map((p) => {
    const canChart = Boolean(S.series && S.series[p.ticker]);
    const tkCell = canChart
      ? h("button", { class: "ticker-btn", type: "button", onclick: () => openTickerChart(p.ticker), title: `${p.ticker} 주가 차트 보기` },
          h("b", { class: "mono" }, p.ticker),
          p.name ? h("small", null, p.name) : null)
      : [h("b", { class: "mono" }, p.ticker), p.name ? h("div", { class: "muted", style: "font-size:11px" }, p.name) : null];

    return h("tr", null,
      h("td", null, tkCell),
      h("td", { class: "r" }, usd(p.avg_cost)),
      h("td", { class: "r" }, usd(p.price)),
      h("td", { class: `r ${cls(p.pnl)}` }, arw(p.pnl) + pct(p.pnl_pct)),
      h("td", { class: "r" }, p.value_krw != null ? krwShort(p.value_krw) + "원" : usd(p.value, 0)),
      h("td", { class: "r" }, p.weight == null ? "—" : pctAbs(p.weight, 0)));
  });

  const trips = pf.trips.length ? [
    h("div", { class: "eyebrow", style: "margin:14px 0 6px" }, "최근 전량 매도"),
    table([["종목"], ["기간"], ["확정 손익", 1]], pf.trips.slice(0, 5).map((t) => h("tr", null,
      h("td", { class: "mono" }, t.ticker),
      h("td", { class: "muted" }, `${md(t.opened)}→${md(t.closed)}`),
      h("td", { class: `r ${cls(t.gain)}` }, arw(t.gain) + usd(t.gain))))),
  ] : null;

  mount($("#pos-body"),
    rows.length ? table([["종목"], ["매수가", 1], ["현재가", 1], ["수익률", 1], ["평가액", 1], ["비중", 1]], rows)
      : h("p", { class: "muted", style: "margin:0;font-size:13px" }, "현재 보유 종목이 없어요."),
    trips);
}

/* ------------------------------------------------------------- allocation */
function renderAlloc() {
  const pf = activePortfolio();
  const route = S.finviz_switch;
  const routeReady = ["desk", "daily", "finviz"].includes(route?.mode);

  const rows = new Map();
  let targetLabel = "목표";
  let cashTarget = 0;

  if (routeReady) {
    const daily = route.mode === "daily";
    const exits = daily ? route.daily[pf.isSim ? "simulation" : "journal"] : [];
    const inactive = new Set(exits.filter((r) => r.closed || (!route.order_due && !r.basis)).map((r) => r.ticker));
    S.targets.forEach((r) => rows.set(r.ticker, { tk: r.ticker, tgt: inactive.has(r.ticker) ? 0 : r.weight, cur: 0 }));
    cashTarget = (S.cash_target || 0) + S.targets.filter((r) => inactive.has(r.ticker)).reduce((a, r) => a + r.weight, 0);
    if (daily && !route.order_due) targetLabel = "교체일 기준";
  } else if (pf.referenceTargets.length) {
    targetLabel = "기준";
    pf.referenceTargets.forEach((r) => rows.set(r.ticker, { tk: r.ticker, tgt: r.weight, cur: 0 }));
    cashTarget = pf.referenceCash || 0;
  }

  pf.positions.forEach((p) => {
    const row = rows.get(p.ticker) || { tk: p.ticker, tgt: 0, cur: 0 };
    row.cur = p.weight || 0;
    rows.set(p.ticker, row);
  });

  const list = [...rows.values()].sort((a, b) => b.cur - a.cur || b.tgt - a.tgt);
  const eq = pf.marketUsd + Math.max(pf.cashUsd, 0);
  const cashNow = eq > 0 ? Math.max(pf.cashUsd, 0) / eq : 0;
  if (cashTarget > 0.005 || cashNow > 0.005) list.push({ tk: "현금", tgt: cashTarget, cur: cashNow });

  $("#alloc-badge").textContent = !routeReady && pf.paused ? "기존 보유 기준" : pf.badge;
  $("#alloc-sub").textContent = route?.mode === "daily" ? "익절 후 현금 유지 · 명단 변경 때만 재배분" :
    !routeReady && pf.paused ? (pf.pauseReason || "방어 명단 확인 대기") : "";
  mount($("#alloc-legend"),
    h("span", null, swatch("var(--s-account)", "height:8px"), "지금"),
    h("span", null, swatch("var(--s-strategy)", "width:3px;height:12px"), targetLabel));

  // 100% stacked visual bar
  const stackHost = $("#alloc-stack");
  const curSlices = list.filter((r) => r.cur > 0.005);
  if (curSlices.length) {
    mount(stackHost,
      h("div", { class: "stack-bar" }, curSlices.map((r, i) =>
        h("div", {
          class: "stack-seg",
          style: `width:${(r.cur * 100).toFixed(2)}%;background:${r.tk === "현금" ? "var(--context)" : STACK_COLORS[i % STACK_COLORS.length]}`,
          title: `${r.tk} ${pctAbs(r.cur, 1)}`,
        }))),
      h("div", { class: "stack-legend" }, curSlices.map((r, i) =>
        h("span", null,
          h("i", { class: "stack-dot", style: `background:${r.tk === "현금" ? "var(--context)" : STACK_COLORS[i % STACK_COLORS.length]}` }),
          `${r.tk} ${pctAbs(r.cur, 0)}`))));
  } else {
    mount(stackHost);
  }

  if (!list.length) {
    mount($("#alloc-body"), h("p", { class: "muted", style: "margin:0;font-size:13px" }, "비교할 종목이 아직 없어요."));
    return;
  }

  const max = Math.max(0.16, ...list.map((r) => Math.max(r.tgt, r.cur))) * 1.1;
  mount($("#alloc-body"), list.map((r, i) => {
    const canChart = Boolean(S.series && S.series[r.tk]);
    const color = r.tk === "현금" ? "var(--context)" : STACK_COLORS[i % STACK_COLORS.length];
    return h("div", {
      class: `alloc-row${canChart ? " is-click" : ""}`,
      title: `${r.tk} · 지금 ${pctAbs(r.cur)} / ${targetLabel} ${pctAbs(r.tgt)}`,
      onclick: canChart ? () => openTickerChart(r.tk) : null,
    },
      h("span", { class: "tk" }, h("i", { class: "stack-dot", style: `background:${color}` }), r.tk),
      h("div", { class: "track" },
        h("div", { class: "cur", style: `width:${(r.cur / max) * 100}%` }),
        r.tgt > 0 ? h("div", { class: "tgt", style: `left:calc(${(r.tgt / max) * 100}% - 1px)` }) : null),
      h("span", { class: "nums" }, h("b", null, pctAbs(r.cur, 0)), " / ", pctAbs(r.tgt, 0)));
  }));
}

/* ---------------------------------------------------------------- ranking */
function table(head, rows) {
  return h("div", { class: "table-wrap" }, h("table", null,
    h("thead", null, h("tr", null, head.map(([t, r]) => h("th", { class: r ? "r" : null }, t)))),
    h("tbody", null, rows)));
}
function renderRank() {
  const inDefense = S.finviz_switch && S.finviz_switch.mode !== "desk";
  const maxScore = Math.max(0.1, ...S.rankings.map((r) => Math.abs(r.score || 0)));
  const rows = S.rankings.map((r) => {
    const barW = Math.min(100, Math.round((Math.abs(r.score || 0) / maxScore) * 100));
    const barColor = (r.score || 0) >= 0 ? "var(--up)" : "var(--down)";
    return h("tr", { class: r.rank === 7 || r.rank === 12 ? "cutline" : null },
      h("td", { class: "num" }, r.rank),
      h("td", { class: "mono" }, h("b", null, r.ticker)),
      h("td", { class: `r ${cls(r.score)}` },
        h("span", { class: "rank-score" },
          h("span", { class: "rank-bar", "aria-hidden": "true" }, h("i", { style: `width:${barW}%;background:${barColor}` })),
          pct(r.score, 0))),
      h("td", { class: `r muted ${cls(r.mom120)}` }, pct(r.mom120, 0)),
      h("td", { class: "r" }, pctAbs(r.time_weight)),
      h("td", null, h("span", {
        class: r.semis ? "tag semi" : "tag",
        title: `한도 섹터: ${r.sector}${r.semis ? ` (반도체 ${capPct("semis_cap")} 한도)` : ""}`,
      }, r.detail || r.sector)),
      h("td", null,
        r.in_target ? h("span", { class: inDefense ? "tag" : "tag in" }, inDefense ? "복귀 후보" : "선정")
          : r.rank <= 7 ? h("span", { class: "tag" }, "대기") : null,
        r.rank === 7 ? h("span", { class: "cut-label" }, "7위선") : null,
        r.rank === 12 ? h("span", { class: "cut-label" }, "유지선") : null));
  });
  mount($("#rank-body"),
    inDefense ? h("div", { class: "banner", style: "margin-bottom:12px" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"),
      h("span", null, "지금은 SOXX가 100일선 아래라 방어 기준을 적용해요. 100일선 이상으로 돌아오면 아래 TIME 주간 후보 7종목을 기준으로 전환해요.")) : null,
    table([["순위"], ["종목"], ["60일 강세", 1], ["6개월 수익", 1], ["TIME 비중", 1], ["분야"], ["상태"]], rows),
    h("p", { class: "card-foot-note" },
      `한도: 종목 ${capPct("stock_cap")} · 섹터 ${capPct("sector_cap")} · 반도체(점선) ${capPct("semis_cap")}`));
}

/* ----------------------------------------------------------- finviz 30-40-175 */
function renderFinvizLab() {
  const host = $("#finviz-lab");
  const paper = S.finviz_trend_paper;
  const score = S.finviz_score;
  host.hidden = !paper;
  if (!paper) { mount(host); return; }

  const source = {
    research_reconstruction: "자료 복원",
    finviz_sip_close: "월말 자동 저장",
    self_screen_sip_sec: "자체 전종목 스크리너",
  }[paper.source];
  const modeText = { desk: "주간 7종목", finviz: "방어 종목 (30·40·175)", blocked: "확인 대기" }[paper.mode] || paper.mode;
  const targets = paper.new_targets.map((r) => `${r.ticker} ${pctAbs(r.weight, 0)}`);
  if (paper.new_cash_target > 0.0005) targets.push(`현금 ${pctAbs(paper.new_cash_target, 0)}`);
  const symbols = paper.mode === "finviz" ? targets : (paper.effective_date ? (paper.basket_symbols.length ? paper.basket_symbols : ["달러 현금 100%"]) : []);

  let scoreContent = h("p", { class: "muted" }, "월별 성적 비교 대기 중");
  let reviewReady = false;
  if (score?.error) {
    scoreContent = h("p", { class: "err" }, score.error);
  } else if (score) {
    const need = score.review_after || 3;
    const closed = score.closed || 0;
    reviewReady = closed >= need;
    const pctDone = Math.min(100, Math.round((closed / need) * 100));
    const statusLine = closed === 0
      ? `${score.forward_from}부터 자동 채점 (완료 0/${need}개월)`
      : reviewReady
        ? `${need}개월 완료 · 방어 종목 교체 검토 시점`
        : `진행 중 (${closed}/${need}개월 완료)`;
    const shown = [...(score.months || [])].reverse().find((m) => m.returns);
    scoreContent = h("div", null,
      h("div", { class: "ui-ctl-label" }, "자동 채점 (30·40·175 vs 기존 월초 방어)"),
      h("p", null, statusLine),
      h("div", { class: "progress-bar", "aria-hidden": "true" }, h("i", { style: `width:${pctDone}%` })),
      closed > 0 ? h("p", null,
        `누적 · 대안 `, h("b", { class: `mono ${cls(score.total.sma30_40_175)}` }, pct(score.total.sma30_40_175)),
        " vs 월초 ", h("b", { class: `mono ${cls(score.total.current)}` }, pct(score.total.current)),
        ` · 우세 ${score.wins}/${closed}개월 (방어 전환 ${score.evacuation_months}개월)`) : null,
      shown ? h("p", null,
        `${shown.month}${shown.forward ? (shown.status === "진행 중" ? " (진행 중)" : "") : shown.late ? " (늦게 만든 달 · 참고)" : " (참고)"} · 대안 `,
        h("b", { class: `mono ${cls(shown.returns.sma30_40_175)}` }, pct(shown.returns.sma30_40_175)),
        " vs 월초 ", h("b", { class: `mono ${cls(shown.returns.current)}` }, pct(shown.returns.current))) : null);
  }

  mount(host,
    h("header", null,
      h("h2", null, "방어 종목 대안 실험 (30·40·175일선)"),
      h("span", { class: "sub" }, "추세 필터 후보를 매달 자동 채점"),
      h("div", { class: "right" },
        h("span", { class: reviewReady ? "status-pill is-accent" : "status-pill" },
          reviewReady ? "교체 검토" : "주문 미반영"))),
    h("div", { class: "lab-grid" },
      h("div", { class: "lab-box" },
        h("div", { class: "ui-ctl-label" }, "현재 모의 신호"),
        h("p", null, h("b", null, modeText), ` · 기준 ${md(paper.signal_date)}`),
        paper.effective_date ? h("p", null, `명단 기준 ${md(paper.basket_signal_date)}${source ? ` (${source})` : ""}`) : null,
        symbols.length ? h("div", { class: "basket-chips" }, symbols.map((t) => h("span", { class: "tag" }, t))) : null,
        (paper.mode === "blocked" || paper.basket_issue) ? h("p", { class: "muted" }, friendlyWarning(paper.mode === "blocked" ? paper.reason : paper.basket_issue)) : null,
        paper.record_error ? h("p", { class: "err", role: "status" }, paper.record_error) : null),
      h("div", { class: "lab-box" }, scoreContent)));
}

/* ------------------------------------------------------------------ charts */
function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const span = hi - lo, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= count) || 10 * mag;
  const out = [];
  for (let v = Math.floor(lo / step) * step; v <= hi + step * 0.5; v += step) out.push(+v.toFixed(10));
  return out;
}

function lineChart(host, cfg) {
  host.replaceChildren();
  const W = Math.max(280, host.clientWidth);
  const compact = W < 520;
  const endLabels = cfg.endLabels && !compact;
  const H = compact ? Math.min(cfg.height || 260, 225) : cfg.height || 260;
  const m = { l: compact ? 48 : 58, r: endLabels ? 116 : 14, t: endLabels ? 20 : 12, b: 26 };
  const n = cfg.dates.length;
  const xs = (i) => m.l + (n <= 1 ? 0 : (i * (W - m.l - m.r)) / (n - 1));
  let lo = Infinity, hi = -Infinity;
  for (const s of cfg.series) for (const v of s.values) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const mk of cfg.markers || []) if (mk.value != null) { lo = Math.min(lo, mk.value); hi = Math.max(hi, mk.value); }
  if (!isFinite(lo)) { mount(host, h("p", { class: "muted" }, cfg.empty || "표시할 자료가 없어요.")); return; }
  if (compact && cfg.series.filter((s) => !s.context).length > 1) {
    host.appendChild(h("div", { class: "legend chart-legend" }, cfg.series.filter((s) => !s.context).map((s) => {
      const last = [...s.values].reverse().find((v) => v != null);
      return h("span", null, swatch(s.color), `${s.label} ${last == null ? "" : cfg.fmtTip(last)}`);
    })));
  }
  const padv = (hi - lo) * 0.08 || Math.abs(hi) * 0.05 || 1;
  const ticks = niceTicks(lo - padv, hi + padv);
  const t0 = ticks[0], t1 = ticks[ticks.length - 1];
  const ys = (v) => m.t + (H - m.t - m.b) * (1 - (v - t0) / (t1 - t0));
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": cfg.aria || "" }, host);
  const grid = svg("g", { class: "grid" }, root);
  const axis = svg("g", { class: "axis" }, root);
  const text = (parent, attrs, value) => { const t = svg("text", attrs, parent); t.textContent = value; return t; };
  ticks.forEach((v) => {
    svg("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }, grid);
    text(axis, { x: m.l - 8, y: ys(v) + 4, "text-anchor": "end" }, cfg.fmtY(v));
  });
  if (n <= 45) {
    const every = Math.max(1, Math.ceil(64 / ((W - m.l - m.r) / Math.max(1, n - 1))));
    cfg.dates.forEach((d, i) => {
      const isLast = i === n - 1;
      const farEnoughFromEnd = xs(n - 1) - xs(i) >= 44;
      if (isLast || (i % every === 0 && farEnoughFromEnd))
        text(axis, { x: xs(i), y: H - 7, "text-anchor": i === 0 ? "start" : isLast ? "end" : "middle" }, md(d));
    });
  } else {
    let lastMonth = "";
    cfg.dates.forEach((d, i) => {
      const mo = d.slice(0, 7);
      if (mo === lastMonth) return;
      lastMonth = mo;
      if (i === 0 || (xs(i) > m.l + 22 && xs(i) < W - m.r - 10))
        text(axis, { x: xs(i), y: H - 7, "text-anchor": i === 0 ? "start" : "middle" }, `${+d.slice(5, 7)}월`);
    });
  }
  if (cfg.baseline != null && cfg.baseline >= t0 && cfg.baseline <= t1)
    svg("line", { class: "baseline", x1: m.l, x2: W - m.r, y1: ys(cfg.baseline), y2: ys(cfg.baseline) }, root);
  const ordered = [...cfg.series].sort((a, b) => (a.context ? 0 : 1) - (b.context ? 0 : 1));
  for (const s of ordered) {
    let d = "", pen = false;
    s.values.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${xs(i).toFixed(1)},${ys(v).toFixed(1)}`;
      pen = true;
    });
    svg("path", {
      d, fill: "none",
      style: `stroke:${s.color};stroke-width:${s.width || 2.1};stroke-linejoin:round;stroke-linecap:round${s.dash ? `;stroke-dasharray:${s.dash}` : ""}`,
    }, root);
  }
  const main = cfg.series.filter((s) => !s.context);
  if (endLabels) {
    const labels = main.map((s) => {
      let i = s.values.length - 1;
      while (i > 0 && s.values[i] == null) i--;
      return { s, v: s.values[i], x: xs(i), y: ys(s.values[i]) };
    }).filter((L) => L.v != null).sort((a, b) => a.y - b.y);
    for (const L of labels) L.y = Math.max(m.t + 6, Math.min(H - m.b - 18, L.y));
    for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 28) labels[i].y = labels[i - 1].y + 28;
    for (const L of labels) {
      svg("circle", { cx: L.x, cy: ys(L.v), r: 3.5, style: `fill:${L.s.color};stroke:var(--surface);stroke-width:2` }, root);
      text(root, { class: "endlabel", x: W - m.r + 10, y: L.y - 2, style: "fill:var(--ink)" }, L.s.label);
      text(root, { class: "endlabel", x: W - m.r + 10, y: L.y + 13, style: "fill:var(--ink-2)" }, cfg.fmtTip(L.v));
    }
  }
  const idx = new Map(cfg.dates.map((d, i) => [d, i]));
  for (const mk of cfg.markers || []) {
    const i = idx.get(mk.date);
    if (i == null || mk.value == null) continue;
    const x = xs(i), y = ys(mk.value), s = 6.5;
    const pts = mk.shape === "up"
      ? `${x},${y - s} ${x - s},${y + s * 0.8} ${x + s},${y + s * 0.8}`
      : `${x},${y + s} ${x - s},${y - s * 0.8} ${x + s},${y - s * 0.8}`;
    svg("polygon", { points: pts, style: `fill:${mk.fill};stroke:${mk.stroke};stroke-width:1.8;stroke-linejoin:round` }, root);
  }
  const cross = svg("line", { class: "cross", y1: m.t, y2: H - m.b, style: "opacity:0" }, root);
  const dots = main.map((s) => svg("circle", { r: 4, style: `fill:${s.color};stroke:var(--surface);stroke-width:2;opacity:0` }, root));
  const tip = h("div", { class: "tooltip", role: "presentation" });
  host.appendChild(tip);
  host.tabIndex = 0;
  let cur = n - 1;
  const show = (i) => {
    cur = Math.max(0, Math.min(n - 1, i));
    const x = xs(cur);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.style.opacity = 1;
    main.forEach((s, k) => {
      const v = s.values[cur];
      dots[k].style.opacity = v == null ? 0 : 1;
      if (v != null) { dots[k].setAttribute("cx", x); dots[k].setAttribute("cy", ys(v)); }
    });
    const marks = (cfg.markers || []).filter((mk) => mk.date === cfg.dates[cur]);
    mount(tip, h("div", { class: "d" }, cfg.dates[cur]),
      main.map((s) => h("div", { class: "row" }, h("span", null, swatch(s.color), s.label),
        h("b", null, s.values[cur] == null ? "—" : cfg.fmtTip(s.values[cur])))),
      marks.map((mk) => h("div", { class: "row" }, h("span", null, mk.label))));
    tip.style.opacity = 1;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(W - tw - 4, Math.max(0, x > W * 0.58 ? x - tw - 14 : x + 14)) + "px";
    tip.style.top = m.t + 6 + "px";
  };
  const hide = () => { cross.style.opacity = 0; dots.forEach((d) => (d.style.opacity = 0)); tip.style.opacity = 0; };
  const overlay = svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, root);
  overlay.addEventListener("pointermove", (e) => {
    const r = root.getBoundingClientRect();
    const px = ((e.clientX - r.left) * W) / r.width;
    show(Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1)));
  });
  overlay.addEventListener("pointerleave", hide);
  host.onkeydown = (e) => {
    if (e.key === "ArrowLeft") { show(cur - 1); e.preventDefault(); }
    if (e.key === "ArrowRight") { show(cur + 1); e.preventDefault(); }
    if (e.key === "Escape") hide();
  };
  host.onfocus = () => show(cur);
  host.onblur = hide;
}

function tableView(host, dates, cols) {
  const rows = dates.map((d, i) => h("tr", null, h("td", { class: "mono" }, d),
    cols.map((c) => h("td", { class: "r" }, c.values[i] == null ? "—" : c.fmt(c.values[i]))))).reverse();
  mount(host, h("div", { class: "scroll" }, table([["날짜"], ...cols.map((c) => [c.label, 1])], rows)));
}

function renderExitComparison(pf) {
  const host = $("#exit-comparison");
  if (!host) return;
  const c = pf.isSim && S.sim_account?.exit_comparison;
  host.hidden = !c || S.session.date < c.start;
  if (host.hidden) return mount(host);
  const open = !!host.querySelector("details[open]");
  const official = c.rows.find((r) => r.active);
  const title = md(c.start) + " 이후 모의 비교";
  const status = c.pending ? md(c.pending) + " 정산 대기" : official
    ? `기본 ${official.multiple}배 ${pct(official.gain, 2)} · 원화` : "첫 정산 전";
  const summary = h("summary", null, title, h("span", { class: "paper-status" }, status));
  const body = official ? [
    h("p", null, `${md(c.through)} 종가까지 ${c.sessions}거래일 · 방어 ${c.defense}일`,
      c.skipped ? ` · 개장 전 기록이 없어 보유를 유지한 날 ${c.skipped}일` : ""),
    h("table", { class: "profit-grid", "aria-label": "기본 데스크 적용 이후 익절 기준별 원화 모의 성과" },
      h("thead", null, h("tr", null, ["익절 기준", "원화 수익률", "최대낙폭", "익절"].map(
        (label) => h("th", { scope: "col" }, label)))),
      h("tbody", null, c.rows.map((r) => h("tr", { class: r.active ? "chosen" : "" },
        h("th", { scope: "row" }, r.multiple ? `${r.multiple}배${r.active ? " · 기본" : ""}` : "익절 없음"),
        h("td", null, h("span", { class: cls(r.gain) }, pct(r.gain, 2))),
        h("td", null, pct(r.drawdown, 2)), h("td", null, r.exits + "건"))))),
  ] : h("p", null, c.pending
    ? "네 계좌의 정산 날짜가 같아지면 결과를 함께 표시합니다."
    : "첫 거래일 정산 후 수익률과 최대낙폭, 익절 건수가 표시됩니다.");
  mount(host, h("details", { open }, summary, body, h("p", null,
    "같은 가정 계좌에서 방어일 익절 기준만 바꿔 비교합니다. 12월 28일부터 네 경로 모두 명단 교체 때 상위 4종목에 각 25%를 배분합니다. 시가 교체, 수수료 0원 기준입니다.")));
}

function renderAccount() {
  const pf = activePortfolio();
  renderExitComparison(pf);
  const hs = pf.history;
  const host = $("#account-chart");
  $("#account-badge").textContent = pf.badge;
  $("#account-sub").textContent = pf.isSim
    ? (accountCur === "krw" ? "원화 평가액 · TIME ETF 같은 원금 비교" : "달러($) 평가액 추이")
    : (accountCur === "krw" ? "원화 환산 종가" : "달러($) 종가");

  if (!hs || !hs.dates.length) {
    mount(host, h("p", { class: "muted", style: "margin:0" }, "표시할 계좌 추이가 없어요."));
    return;
  }

  if (tableMode.account) {
    const cols = [
      { label: "내 계좌(원)", values: hs.krw, fmt: krw },
      { label: "내 계좌($)", values: hs.usd, fmt: (v) => usd(v, 0) },
    ];
    if (pf.isSim && hs.etf_krw?.some((v) => v != null)) {
      cols.push({ label: "TIME ETF(원)", values: hs.etf_krw, fmt: krw });
    }
    tableView(host, hs.dates, cols);
    return;
  }

  if (accountCur === "usd") {
    lineChart(host, {
      dates: hs.dates,
      series: [{ label: "내 계좌", values: hs.usd, color: "var(--s-account)", width: 2.3 }],
      baseline: pf.seedUsd,
      fmtY: (v) => usd(v, 0),
      fmtTip: (v) => usd(v, 0),
      endLabels: true,
      height: 245,
      aria: "내 계좌 달러 평가액 추이",
    });
    return;
  }

  const series = [{ label: "내 계좌", values: hs.krw, color: "var(--s-account)", width: 2.4 }];
  if (pf.isSim && hs.etf_krw?.some((v) => v != null)) {
    series.push({ label: "TIME ETF", values: hs.etf_krw, color: "var(--s-etf)", width: 1.8 });
  }
  lineChart(host, {
    dates: hs.dates,
    series,
    baseline: pf.seedKrw,
    fmtY: krwShort,
    fmtTip: (v) => krwShort(v) + "원",
    endLabels: true,
    height: 245,
    aria: "내 계좌 원화 평가액 추이",
  });
}

function renderPrice() {
  const tks = Object.keys(S.series);
  const pf = activePortfolio();
  if (!priceTicker || !S.series[priceTicker]) {
    priceTicker = (pf.positions[0] && S.series[pf.positions[0].ticker] && pf.positions[0].ticker)
      || (S.targets[0] && S.series[S.targets[0].ticker] && S.targets[0].ticker)
      || tks[0];
  }
  mount($("#price-tickers"), tks.map((t) => h("button", {
    type: "button", "aria-pressed": String(t === priceTicker),
    onclick: () => { priceTicker = t; renderPrice(); },
  }, t)));
  const tri = (fill, stroke) => {
    const s = svg("svg", { width: 12, height: 10 });
    svg("polygon", { points: "6,1 1,9 11,9", style: `fill:${fill};stroke:${stroke};stroke-width:1.6` }, s);
    return s;
  };
  mount($("#price-legend"),
    h("span", null, tri("var(--s-account)", "var(--s-account)"), pf.isSim ? "가정 매수·익절" : "내 매수·매도"),
    h("span", null, tri("var(--surface)", "var(--s-strategy)"), "전략 편입·편출"));
  const s = S.series[priceTicker];
  if (!s) { mount($("#price-chart"), h("p", { class: "muted" }, "표시할 종목이 없어요.")); return; }
  $("#price-title").textContent = `${priceTicker} 주가 차트`;
  const markers = s.marks.map((mk) => {
    const me = mk.kind.startsWith("me_"), buy = mk.kind.endsWith("buy");
    return {
      date: mk.date, value: mk.price, shape: buy ? "up" : "down",
      fill: me ? "var(--s-account)" : "var(--surface)", stroke: me ? "var(--s-account)" : "var(--s-strategy)",
      label: `${me ? "내" : "전략"} ${buy ? "매수" : "매도"}${mk.qty ? ` ${qtyFmt(mk.qty)}주` : ""} @ ${usd(mk.price)}`,
    };
  });
  if (pf.isSim) {
    for (const fill of S.sim_account.events || []) {
      if (fill.kind === "profit" && fill.ticker === priceTicker && fill.date >= s.dates[0]) {
        markers.push({ date: fill.date, value: fill.price, shape: "down",
          fill: "var(--s-account)", stroke: "var(--s-account)", label: `가정 익절 @ ${usd(fill.price)}` });
      }
    }
    const sp = pf.positions.find((p) => p.ticker === priceTicker);
    if (sp && sp.opened && sp.avg_cost) {
      markers.push({
        date: sp.opened, value: sp.avg_cost, shape: "up",
        fill: "var(--s-account)", stroke: "var(--s-account)",
        label: `11/1~ 가정 매수 @ ${usd(sp.avg_cost)}`,
      });
    }
  }
  lineChart($("#price-chart"), {
    dates: s.dates, series: [{ label: priceTicker, values: s.close, color: "var(--ink-2)", width: 1.8 }],
    markers, fmtY: (v) => usd(v, v < 20 ? 2 : 0), fmtTip: (v) => usd(v), height: 270, aria: `${priceTicker} 종가와 매매 시점`,
  });
}

/* ---------------------------------------------------------------- journal */
const TYPE_KO = { buy: "매수", sell: "매도", deposit: "입금", withdraw: "출금" };
function syncForm() {
  const f = $("#jform"), cash = f.type.value === "deposit" || f.type.value === "withdraw";
  $$(".f-trade", f).forEach((n) => (n.hidden = cash));
  $(".f-cash", f).hidden = !cash;
}
function renderJournal() {
  const pf = activePortfolio();
  const tickers = new Set([
    ...S.targets.map((r) => r.ticker),
    ...S.rankings.map((r) => r.ticker),
    ...S.account.positions.map((p) => p.ticker),
    ...pf.positions.map((p) => p.ticker),
  ]);
  mount($("#tickers"), [...tickers].map((t) => h("option", { value: t })));
  const f = $("#jform");
  if (!f.date.value) f.date.value = S.session.date;
  if (!S.journal.length) {
    mount($("#journal-body"), h("p", { class: "muted", style: "margin:4px 0 0;font-size:12.5px" },
      "아직 실제 매매 기록이 없어요. 기록을 넣기 전까지는 ‘11/1~ 가정’ 계좌로 보여 드려요."));
    return;
  }
  const rows = S.journal.map((e) => {
    const trade = e.type === "buy" || e.type === "sell";
    const del = h("button", { class: "linkbtn", type: "button" }, "삭제");
    del.addEventListener("click", async () => {
      if (del.dataset.armed !== "1") {
        del.dataset.armed = "1"; del.textContent = "삭제 확인"; del.classList.add("down");
        setTimeout(() => { del.dataset.armed = ""; del.textContent = "삭제"; del.classList.remove("down"); }, 3500);
        return;
      }
      try {
        const r = await api(`/api/trades/${encodeURIComponent(e.id)}`, { method: "DELETE" });
        S = r.state; render(); toast("기록을 지웠어요");
      } catch (err) { toast(err.message); }
    });
    return h("tr", null,
      h("td", { class: "mono" }, e.date),
      h("td", null, h("span", { class: `tag ${e.type === "buy" ? "buy" : e.type === "sell" ? "sell" : ""}` }, TYPE_KO[e.type])),
      h("td", { class: "mono" }, e.ticker || ""),
      h("td", { class: "r" }, trade ? qtyFmt(e.qty) : ""),
      h("td", { class: "r" }, trade ? usd(e.price) : ""),
      h("td", { class: "r" }, usd(trade ? e.qty * e.price : e.amount)),
      h("td", { class: "muted" }, e.note || ""),
      h("td", { class: "r" }, del));
  });
  mount($("#journal-body"), table([["날짜"], ["종류"], ["종목"], ["수량", 1], ["단가", 1], ["금액", 1], ["메모"], [""]], rows));
}

function renderNotes() {
  const st = S.model.stats;
  mount($("#notes"),
    h("p", null, h("b", null, "SOXX 100일선 전환: "),
      "전날 SOXX 종가가 100일 평균 아래면 미국 대형주 중 하루·3일 상대거래량 순위로 5종목을 추적해요. 적격 종목은 25위까지 유지하고 같은 업종은 두 자리까지 둬요. 명단이 바뀔 때 이 5개 중 상위 4개에 각 25%를 배분해요. 다섯째는 다음 교체까지 추적만 하고 전량 익절한 자리는 현금으로 둬요. SOXX가 100일선 이상이면 TIME 주간 7종목으로 돌아가요."),
    h("p", null, h("b", null, "TIME 주간 7종목: "),
      "TIME 펀드 미국 종목 중 60일 강세 점수(잔차 모멘텀, 2026-11-21 적용) 상위 7개 선정, 기존 종목은 12위 안 유지. ",
      `한도: 종목 ${capPct("stock_cap")} · 섹터 ${capPct("sector_cap")} · 반도체(미분류 포함) ${capPct("semis_cap")}. 초과분은 현금 유지.`),
    h("p", null, h("b", null, "11/1~ 가정 계좌: "),
      "11월부터 수수료 0원, 시가 교체로 계산해요. 12월 11일까지 월초 방어, 14~24일에는 5종목 역변동성 배분, 28일부터 4종목 동일비중을 적용해요. 14일부터 변동성 1배로 익절가를 정하고 개장 15분 뒤부터 정규장 1분봉 고가가 지정가보다 1센트 이상 높으면 지정가 체결로 집계해요."),
    h("p", null, h("b", null, `과거 모의 주의 (${md(S.model.start)}~ · 원화 · 개장가 가정): `),
      `7종목 모의 ${pct(st.total)}(최악 ${pct(st.mdd)}) vs TIME ETF ${pct(S.model.etf_total)}. 과거 선택편향이 있으며 미래 수익을 보장하지 않아요.`),
    h("p", null, h("b", null, "자료 출처: "),
      `TIME PDF · Yahoo Finance · Alpaca SIP · 생성 ${S.generated_at} (한국시간)`));
}

/* ------------------------------------------------------------------ wiring */
function wire() {
  const bar = $(".topbar");
  new ResizeObserver(() => document.documentElement.style.setProperty("--bar-height", `${bar.offsetHeight}px`)).observe(bar);
  document.addEventListener("click", (e) => {
    const button = e.target.closest("[data-jump]");
    if (!button) return;
    const nav = button.closest(".section-nav");
    if (nav) $$("button[data-jump]", nav).forEach((b) => b.classList.toggle("is-active", b === button));
    jumpTo(button.dataset.jump);
  });
  $("#btn-refresh").addEventListener("click", () => load("refresh"));
  $$("[data-action='refresh']").forEach((btn) => btn.addEventListener("click", () => load("refresh")));
  $("#risk-drawer-close").addEventListener("click", () => {
    riskDrawerOpen = false;
    $("#risk-rules-panel").hidden = true;
    if (S) renderTiles();
  });
  $$("#acct-cur button").forEach((btn) => btn.addEventListener("click", () => {
    accountCur = btn.dataset.cur;
    $$("#acct-cur button").forEach((b) => b.classList.toggle("on", b === btn));
    if (S) renderAccount();
  }));

  const up = $("#btn-update");
  up.addEventListener("click", async () => {
    if (up.dataset.armed !== "1") {
      up.dataset.armed = "1"; up.textContent = "한 번 더 누르면 시작";
      setTimeout(() => { up.dataset.armed = ""; up.textContent = "펀드 받기"; }, 4000);
      return;
    }
    up.disabled = true; up.textContent = "받는 중…";
    try {
      const r = await post("/api/update-data");
      S = r.state; render();
      toast(r.briefing.ok ? "펀드 자료와 브리핑을 새로 받았어요" : "갱신 실패: " + (r.briefing.log || []).slice(-1)[0]);
    } catch (e) { toast(e.message); }
    finally { up.disabled = false; up.dataset.armed = ""; up.textContent = "펀드 받기"; }
  });
  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("desk-theme", next); } catch (_) { /* storage unavailable */ }
    if (S) { renderPrice(); renderAccount(); }
    window.dispatchEvent(new CustomEvent("desk:theme", { detail: next }));
  });
  $("#acct-table").addEventListener("click", (e) => { tableMode.account = !tableMode.account; e.target.textContent = tableMode.account ? "차트" : "표로 보기"; renderAccount(); });

  const f = $("#jform");
  f.type.addEventListener("change", syncForm);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    $("#jerr").textContent = "";
    const body = Object.fromEntries(new FormData(f).entries());
    try {
      const r = await post("/api/trades", body);
      S = r.state; render();
      ["ticker", "qty", "price", "amount", "note"].forEach((k) => (f[k].value = ""));
      toast(`${TYPE_KO[r.entry.type]} 기록을 추가했어요`);
    } catch (err) { $("#jerr").textContent = err.message; }
  });
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (S) { renderPrice(); renderAccount(); } }, 150); });
  setInterval(() => { if (!document.hidden && !offline) load(); }, 120000);
}

/* ------------------------------------------------------------------ tabs */
function showTab() {
  const tabs = $$(".tabs .tab");
  const cur = tabs.find((a) => a.getAttribute("href") === location.hash) || tabs[0];
  const name = cur.getAttribute("href").slice(1);
  const previous = document.body.dataset.tab;
  if (previous && previous !== name) tabScroll.set(previous, scrollY);
  for (const a of tabs) {
    a.setAttribute("aria-selected", String(a === cur));
    const panel = document.getElementById(a.getAttribute("aria-controls"));
    if (panel) panel.hidden = a !== cur;
  }
  document.body.dataset.tab = name;
  $("#brand-sub").textContent = cur.dataset.sub || cur.textContent;
  document.title = name === "desk" ? "야간 데스크" : `${cur.textContent} · 야간 데스크`;
  if (S) {
    if (name === "desk") { renderAccount(); }
    if (name === "records") { renderPrice(); bindSectionSpy($("#records-nav")); }
    if (name === "lab") { bindSectionSpy($("#lab-nav")); }
  }
  window.dispatchEvent(new CustomEvent("desk:tab", { detail: name }));
  if (previous !== name) scrollTo({ top: tabScroll.get(name) || 0, behavior: "instant" });
}

try { const t = localStorage.getItem("desk-theme"); if (t) document.documentElement.dataset.theme = t; } catch (_) { /* storage unavailable */ }
{ const q = new URLSearchParams(location.search).get("theme"); if (q === "light" || q === "dark") document.documentElement.dataset.theme = q; }
wire();
syncForm();
load();
window.addEventListener("hashchange", showTab);
document.addEventListener("DOMContentLoaded", showTab);
