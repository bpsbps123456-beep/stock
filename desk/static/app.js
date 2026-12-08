"use strict";
/* 야간 데스크 — renders /api/state. No dependencies. All DOM is built with h()/svg(), so
   text (journal notes, fund names, tickers) is always set as text, never parsed as HTML.
   Charts are hand-built SVG: hover crosshair, keyboard stepping, end labels, table twin. */

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
let S = null;
let priceTicker = null;
let planAmount = null;
let offline = false;
const tableMode = { model: false, account: false };
const tabScroll = new Map();
const navObservers = new WeakMap();
// 비중 상한은 서버의 config.RULE을 그대로 보여 준다(2026-10-10 반도체 60%→50%).
const capPct = (key) => (S && S.rule && S.rule[key] != null ? `${Math.round(S.rule[key] * 100)}%` : "—");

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
const mount = (root, ...kids) => { root.replaceChildren(); append(root, kids); };
const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}
const swatch = (color, style = "") => h("i", { class: "swatch", style: `background:${color};${style}` });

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

/* ------------------------------------------------------------------ format */
const nf = (v, d) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = (v, d = 2) => (v == null ? "—" : (v < 0 ? "−$" : "$") + nf(Math.abs(v), d));
const krw = (v) => (v == null ? "—" : Math.round(v).toLocaleString("ko-KR") + "원");
const krwShort = (v) => {
  if (v == null) return "—";
  const a = Math.abs(v), s = v < 0 ? "−" : "";
  if (a >= 1e8) return s + (a / 1e8).toFixed(a >= 1e9 ? 1 : 2) + "억";
  if (a >= 1e4) return s + Math.round(a / 1e4).toLocaleString("ko-KR") + "만";
  return s + Math.round(a).toLocaleString("ko-KR");
};
const pct = (v, d = 1) => (v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(d) + "%");
const pctAbs = (v, d = 1) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
const qtyFmt = (v) => (v == null ? "—" : v >= 100 ? nf(v, 1) : String(+Number(v).toFixed(4)));
const md = (s) => { if (!s) return "—"; const [, m, d] = s.split("-"); return `${+m}/${+d}`; };
const cls = (v) => (v == null || v === 0 ? "" : v > 0 ? "up" : "down");
const arw = (v) => (v == null || v === 0 ? "" : v > 0 ? "▲ " : "▼ ");
const daysSince = (d) => Math.max(0, Math.floor((Date.now() - new Date(d + "T00:00:00+09:00")) / 864e5));
const hhmm = (s) => (s || "").split(" ").pop();

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 3400);
}

/* ----------------------------------------------------------- friendly copy */
function friendlyReason(text) {
  if (!text) return "";
  return text
    .replace("60일 잔차 모멘텀", "60일 강세 점수")
    .replace("월말 재무·추세 조건 통과 · 상대거래량", "월말 재무·추세 통과 · 거래량 급증")
    .replace("월초 한 자리 1/7", "월초 균등 배분(1/7)")
    .replace("수익률 순위에 없음 · 다음 재조정일에 다시 판단합니다", "순위 밖 종목이에요 · 다음 정기 교체 때 다시 봐요")
    .replace("다른 종목의 상한 초과분을 배분받아", "다른 종목 한도 초과분을 나눠 받아")
    .replace("상한 적용:", "한도 적용:");
}

function friendlyWarning(text) {
  if (!text) return "";
  return text
    .replace("‘자료 갱신’을 눌러 주세요.", "위 ‘펀드 자료 받기’를 눌러 주세요.")
    .replace("아직 없습니다.", "아직 없어요.")
    .replace("없습니다.", "없어요.")
    .replace("아직 반영되지 않았습니다.", "아직 들어오지 않았어요.")
    .replace("전일 종가로 계산했습니다.", "어제 종가로 먼저 계산했어요.")
    .replace("확인할 수 없습니다.", "확인하기 어려워요.")
    .replace("산출을 보류합니다.", "계산을 잠시 멈췄어요.")
    .replace("신호를 계산합니다.", "신호를 계산해요.")
    .replace("종목이 있습니다.", "종목이 있어요.")
    .replace("먼저 기록하세요.", "먼저 적어 주세요.")
    .replace("실행 중입니다. 끝나면 새 자료로 다시 계산합니다.", "받는 중이에요. 끝나면 자동으로 새로 계산해요.")
    .replace("순위·계산에서 빠졌습니다(몇 분 뒤 한 번 더 받아 봅니다):", "순위와 계산에서 잠시 뺐어요(몇 분 뒤 다시 시도해요):")
    .replace("직전 가격으로 채웠습니다:", "직전 종가로 대신 채웠어요:");
}

function friendlySwitchReason(reason) {
  const map = {
    "100일선 회복 · 주간 전략으로 복귀": "SOXX가 100일 평균 위로 돌아와서 TIME 7종목 전략으로 복귀해요.",
    "주간 전략 정기 교체": "매주 첫 미국장 정기 교체일이에요.",
    "주간 전략 보유": "오늘은 정기 교체일이 아니에요.",
    "100일선 이탈 · 월초 FINVIZ로 전환": "SOXX가 100일 평균 아래로 내려와서 대피 바스켓으로 바꿔요.",
    "월 첫 거래일 · FINVIZ 명단 갱신": "새 달 첫 거래일이라 이달 대피 바스켓 종목으로 갈아타요.",
    "월초 FINVIZ 보유": "이달 대피 바스켓을 그대로 들고 가는 날이에요.",
  };
  return map[reason] || reason || "";
}

/* --------------------------------------------------------------------- api */
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  } catch (_) {
    setOffline(true);
    throw new Error("데스크 서버와 연결이 끊어졌어요. ‘야간데스크.cmd’를 다시 실행해 주세요.");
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
    h("span", null, "시세와 7종목 신호를 계산하고 있어요. 하루 첫 실행은 주가를 새로 받느라 조금 걸릴 수 있어요 — 끝나면 자동으로 채워져요."))), 1200);
  try {
    S = kind === "refresh" ? await api("/api/refresh", { method: "POST", body: "{}" }) : await api("/api/state");
    render();
    if (kind === "refresh") toast("최신 시세를 불러왔어요");
  } catch (e) {
    if (!offline) toast("화면 자료를 불러오지 못했어요. " + e.message);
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
function render() {
  renderChips(); renderWarnings(); renderTicket(); renderTiles();
  renderRisk(); renderPositions(); renderJournal(); renderAlloc();
  renderAccount(); renderPrice(); renderRank(); renderFinvizLab();
  renderModel(); renderResearchComparison(); renderNotes();
  bindSectionSpy($("#records-nav"));
  bindSectionSpy($("#lab-nav"));
  document.dispatchEvent(new CustomEvent("desk:state"));  // 시즌 계기판(season.js)이 첫 계산 뒤 불러온다
}

function renderChips() {
  const st = S.status, ses = S.session;
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));
  mount($("#chips"),
    chip("다음 미국장", `${ses.label} ${hhmm(ses.open_kst)}`),
    chip("TIME 펀드", md(st.pdf)),
    chip("확정 종가", md(st.last_close)),
    chip("시세", st.quotes_at || "—"),
    chip("환율", `${nf(S.fx, 0)}원`));
}

function renderWarnings() {
  mount($("#warnings"), S.status.warnings.map((w) =>
    h("div", { class: "banner" }, h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", null, friendlyWarning(w)))));
}

/* ------------------------------------------------------------ order ticket */
const targetOf = (tk) => S.targets.find((r) => r.ticker === tk);

function priceLine(r) {
  if (!r || r.price == null) return null;
  const q = r.quote || {};
  const when = q.session ? `${q.session} ${q.time_kst || ""}` : `${md(r.last_close_date)} 종가`;
  return [
    "현재 ", h("b", { class: "mono" }, usd(r.price)), " ", h("span", { class: "muted" }, `(${when})`),
    r.change != null ? [" · ", h("span", { class: cls(r.change) }, arw(r.change) + pct(r.change, 2))] : null,
  ];
}

function orderLine(a, i, hasBook) {
  const r = targetOf(a.ticker);
  const buy = a.side === "BUY";
  const why = r ? r.reasons.map(friendlyReason).join(" · ") : (a.side === "SELL" ? "이번 목표에서 빠져서 전량 정리해요" : "");
  const qty = a.qty != null
    ? [h("div", { class: "big" }, `${qtyFmt(a.qty)}주`), h("div", { class: "small" }, `정수 주 ${a.whole ?? 0}주 · 약 ${usd(a.amount, 0)}`)]
    : [h("div", { class: "big" }, pctAbs(a.target_weight, 0)), h("div", { class: "small" }, hasBook ? "시세 확인이 필요해요" : "아래에 투자 금액을 적으면 수량이 나와요")];
  const fill = () => prefill(a.ticker, a.side, a.qty, a.price);
  return h("div", {
    class: "order", style: `animation-delay:${60 + i * 55}ms`, tabindex: "0", role: "button",
    "aria-label": `${a.ticker} ${buy ? "매수" : "매도"} 내역을 매매 기록에 자동 입력`, onclick: fill,
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fill(); } },
  },
    h("span", { class: `stamp ${buy ? "buy" : "sell"}` }, buy ? "▲ 매수" : "▼ 매도", h("small", null, buy ? "BUY" : "SELL")),
    h("div", null,
      h("div", null, h("span", { class: "o-ticker" }, a.ticker), h("span", { class: "o-name" }, r ? r.name : "")),
      h("div", { class: "o-why" }, why, r && r.since ? h("span", { class: "muted" }, ` · 편입일 ${md(r.since)}`) : null),
      h("div", { class: "o-price" }, priceLine(r), ` · 목표 비중 ${pctAbs(a.target_weight, 0)}`)),
    h("div", { class: "o-qty" }, qty));
}

function modeBox(route) {
  if (!route) return null;
  const finviz = route.mode === "finviz";
  const desk = route.mode === "desk";
  const pillText = desk ? "TIME 주간 7종목 모드" : finviz ? "대피 바스켓 모드 (FINVIZ)" : "잠시 확인 중";
  const pillCls = desk ? "status-pill is-ok" : finviz ? "status-pill is-accent" : "status-pill is-warn";
  const why = desk
    ? "반도체 지수(SOXX)가 100일 평균 위예요. 평소처럼 TIME 주간 7종목 전략을 따라요."
    : finviz
      ? "반도체 지수(SOXX)가 100일 평균 아래라 이달 대피 바스켓(FINVIZ)으로 방어 중이에요."
      : "최신 종가나 대피 바스켓 명단을 확인하는 중이라 주문 계산을 잠시 멈췄어요.";
  const source = { research_reconstruction: "당시 자료로 복원", finviz_close: "FINVIZ 월말 명단" }[route.source];
  const targets = (route.new_targets || []).map((r) => `${r.ticker} ${pctAbs(r.weight, 0)}`);
  if (route.new_cash_target > 0.0005) targets.push(`달러 현금 ${pctAbs(route.new_cash_target, 0)}`);

  return h("section", { class: "mode-box", "aria-label": "현재 전략 모드" },
    h("div", { class: "mode-top" },
      h("span", { class: "mode-name" }, "지금 전략 모드"),
      h("span", { class: pillCls }, pillText),
      route.order_due ? h("span", { class: "status-pill is-warn" }, "오늘 주문하는 날") : null),
    h("p", { class: "mode-why" }, why),
    h("div", { class: "mode-metrics" },
      h("span", null, "기준일 ", h("b", null, route.signal_date ? md(route.signal_date) : "미확인")),
      h("span", null, "SOXX 종가 ", h("b", null, usd(route.close))),
      h("span", null, "100일 평균 ", h("b", null, usd(route.sma100))),
      route.basket_month && !desk ? h("span", null, "이달 바스켓 ", h("b", null, route.basket_month),
        route.basket_signal_date ? ` (${md(route.basket_signal_date)} 기준${source ? ` · ${source}` : ""})` : null) : null),
    finviz && targets.length ? h("div", { class: "basket-chips" }, targets.map((t) => h("span", { class: "tag" }, t))) : null,
    route.order_due && route.reason ? h("p", { class: "t-meta" }, friendlySwitchReason(route.reason)) : null,
    route.record_error ? h("p", { class: "t-meta", role: "status" }, route.record_error) : null);
}

function renderTicket() {
  const ses = S.session, acct = S.account;
  const hasBook = acct.positions.length > 0 || acct.funded;
  const route = S.finviz_switch;
  const blocked = !route || (route.mode !== "desk" && route.mode !== "finviz");
  const finviz = route?.mode === "finviz";

  const head = h("div", { class: "t-head" },
    h("div", null,
      h("div", { class: "eyebrow" }, "오늘의 주문 안내"),
      h("div", { class: "t-title" }, `${ses.label} 미국장`),
      h("div", { class: "t-meta" }, "미국 정규장 시작 ", h("b", null, hhmm(ses.open_kst)), " (한국시간)",
        !blocked && !finviz ? [
          " · 판단 기준 펀드 ", h("b", null, md(S.status.pdf_used)),
          " · ", ses.rebalance_day ? "이번 주 교체일" : `다음 교체일 ${ses.next_rebalance}`,
        ] : null)),
    route ? h("div", { class: "order-rule" }, "적용 전략", h("span", { class: "flag" }, "SOXX 100일선 전환")) : null);

  const box = modeBox(route);

  if (blocked) {
    mount($("#ticket"), head, box, h("div", { class: "banner ticket-status", role: "status" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"),
      h("span", null, !route
        ? "켜져 있는 데스크 서버가 예전 버전이에요. 실행 창을 닫고 ‘야간데스크.cmd’를 다시 켜 주세요."
        : (friendlyWarning(route.reason) || "시장 전환 자료를 확인하고 있어요. 확인이 끝나면 목표 비중과 주문 수량이 나와요."))));
    return;
  }

  if (route.order_due !== true) {
    const nextText = ses.next_rebalance
      ? `다음 정기 교체일은 ${ses.next_rebalance}이에요. 그전이라도 SOXX가 100일 평균을 넘나들면 바로 주문표가 열려요.`
      : "다음 정기 교체일이나 시장 전환 신호가 뜰 때 주문표가 열려요.";
    mount($("#ticket"), head, box,
      h("div", { class: "rest-box", role: "status" },
        h("span", { class: "rest-ico", "aria-hidden": "true" }, "✓"),
        h("div", null,
          h("strong", null, "오늘은 주문할 게 없어요. 기존 종목을 그대로 들고 가면 돼요."),
          h("p", null, nextText))));
    return;
  }

  let orders = S.actions;
  if (!hasBook) {
    orders = S.targets.map((r) => {
      const amount = planAmount ? r.weight * planAmount : null;
      const q = amount && r.price ? amount / r.price : null;
      return { ticker: r.ticker, side: "BUY", target_weight: r.weight, price: r.price, qty: q, amount, whole: q ? Math.floor(q) : null };
    });
  }
  const active = orders.filter((a) => a.side !== "HOLD");
  const holds = orders.filter((a) => a.side === "HOLD");
  const body = active.map((a, i) => orderLine(a, i, hasBook));
  if (!active.length) {
    const unchanged = finviz && !S.targets.length
      ? "이달 대피 바스켓 조건에 맞는 종목이 없어서 달러 현금을 그대로 들고 가요."
      : `지금 보유 비중이 목표와 거의 같아요(차이 ${pctAbs(S.settings.tolerance, 0)} 이내). 따로 주문하지 않아도 돼요.`;
    body.push(h("div", { class: "order", style: "cursor:default" },
      h("span", { class: "stamp hold" }, "— 유지"),
      h("div", { class: "o-why" }, unchanged), h("div")));
  }
  if (holds.length) {
    body.push(h("div", { class: "holds" },
      h("span", { class: "muted", style: "font-size:12px;align-self:center" }, "그대로 유지"),
      holds.map((a) => h("span", { class: "hold-pill", title: "지금 비중과 목표 비중의 차이가 작아서 주문하지 않아요" },
        h("b", null, a.ticker), `${pctAbs(a.current_weight, 0)} → ${pctAbs(a.target_weight, 0)}`))));
  }
  if (S.cash_target > 0.005) {
    body.push(h("div", { class: "holds" },
      h("span", { class: "muted", style: "font-size:12px;align-self:center" }, "현금 비중"),
      h("span", { class: "hold-pill" }, h("b", null, pctAbs(S.cash_target, 0)),
        finviz ? "대피 바스켓 빈자리 달러 현금" : "비중 한도 적용 후 남는 현금")));
  }
  const steps = hasBook ? null : h("ol", { class: "empty-steps" },
    h("li", null, "먼저 ‘매매 기록·차트’ 탭에서 계좌의 달러 예수금을 ", h("b", null, "입금"), "으로 적어 주세요."),
    h("li", null, "입금 내역을 넣으면 여기서 종목별 필요한 주문 수량을 자동으로 계산해 드려요."),
    h("li", null, "증권사에서 체결한 뒤, 위 종목을 누르면 기록 탭 입력란에 바로 채워져요."));
  const plan = hasBook ? null : h("label", { class: "plan" }, "미리 계산해 볼 금액 ($)",
    h("input", {
      id: "plan", class: "mono", type: "number", min: "0", step: "100", value: planAmount ?? "", placeholder: "10000",
      onchange: (e) => { planAmount = e.target.value ? +e.target.value : null; renderTicket(); },
    }));

  mount($("#ticket"),
    head, box, steps,
    h("div", { class: "orders" }, body),
    h("div", { class: "t-foot" },
      h("span", { class: "grow" }, hasBook
        ? "주문을 체결했다면 종목을 눌러 보세요. ‘매매 기록·차트’ 탭 입력란에 자동으로 채워져요."
        : "매매 기록을 넣기 전이라 목표 비중을 먼저 보여 드려요."),
      plan));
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
  toast(`${tk} ${side === "SELL" ? "매도" : "매수"} 내역을 채워 넣었어요. 실제 체결 날짜·수량·단가를 확인하고 저장해 주세요.`);
}

/* ------------------------------------------------------------------ tiles */
function tile(delay, label, value, foot, valueClass = "") {
  return h("div", { class: "tile", style: `animation-delay:${delay}ms` },
    h("div", { class: "label" }, label),
    h("div", { class: `value ${valueClass}` }, value),
    h("div", { class: "foot" }, foot));
}
function renderTiles() {
  const a = S.account, fx = S.fx;
  const pnl = a.unrealized + a.realized;
  const booked = a.positions.length || a.funded;
  mount($("#tiles"),
    tile(50, [swatch("var(--s-account)"), "내 계좌 평가액"],
      booked ? krw(a.equity * fx) : h("span", { style: "font-size:19px;color:var(--muted)" }, "아직 기록 전"),
      booked
        ? h("span", { class: "mono" }, `${usd(a.equity)} · 현금 ${usd(a.cash)} · 주식 ${usd(a.market_value)}`)
        : "‘매매 기록·차트’ 탭에 입금이나 매수를 적으면 바로 계산돼요"),
    tile(100, "지금까지 총 손익",
      booked
        ? [arw(pnl) + usd(pnl), a.contributed > 0 ? h("small", null, pct(pnl / a.contributed)) : null]
        : h("span", { style: "font-size:19px;color:var(--muted)" }, "—"),
      booked
        ? `팔아서 확정 ${usd(a.realized)} · 보유 중 ${usd(a.unrealized)}`
        : "매도 손익과 보유 손익을 합쳐서 보여 드려요",
      booked ? cls(pnl) : ""));
}

/* ------------------------------------------------------------------- risk */
function friendlyRiskRuleList() {
  return [
    "TIME 7종목 모의 성적이 최근 20거래일 동안 TIME ETF보다 10%p 넘게 뒤져도, 단기 흔들림이라 매매 규칙은 그대로 유지해요.",
    "내 계좌가 고점 대비 −33.2%보다 더 빠지거나(2026 전환 경로 최악 −28.2% 기준), 모의 전략이 −35.3%보다 더 빠지면 새 입금은 멈추고 투자 금액을 다시 점검해요.",
    "내 계좌가 최근 20거래일 동안 TIME ETF보다 16.0%p 넘게 뒤지면, 주문과 체결이 규칙대로였는지 한 번 점검해 봐요.",
    "모의 전략이 최근 120거래일(약 6개월) 동안 TIME ETF보다 못하면, 이 전략을 계속 쓸지 다시 평가해요.",
  ];
}

function friendlyAlertText(text) {
  if (!text) return "";
  return text
    .replace("§3.1 전환·60일 잔차·원화 편도 10bp 기준, 2026-11-21 고정", "2026년 전환 전략 기준")
    .replace("#774·반도체 60% 기준", "2026년 검증 기준")
    .replace("하락했습니다.", "빠졌어요.")
    .replace("벌어졌습니다.", "벌어졌어요.")
    .replace("보류하세요.", "잠시 멈춰 주세요.")
    .replace("다시 점검하세요.", "다시 점검해 보세요.")
    .replace("점검하세요.", "점검해 보세요.")
    .replace("재평가하세요.", "다시 살펴봐 주세요.")
    .replace("낮습니다.", "낮아요.")
    .replace("유지합니다.", "그대로 유지해요.")
    .replace("줄었습니다.", "줄었어요.")
    .replace("나타났습니다.", "나타났어요.")
    .replace("있었습니다.", "있었어요.");
}

function renderRisk() {
  const LV = { warning: ["!", "주의"], serious: ["!!", "경고"], critical: ["×", "위험"] };
  const hasAlerts = S.risk.length > 0;
  mount($("#risk-badge"), hasAlerts
    ? h("span", { class: "status-pill is-alert" }, `확인 필요 ${S.risk.length}건`)
    : h("span", { class: "status-pill is-ok" }, "이상 없음"));
  $("#risk-sub").textContent = hasAlerts
    ? "아래 안내를 먼저 확인해 주세요"
    : "위험 기준을 넘은 항목이 없어요";

  mount($("#risk-body"),
    hasAlerts
      ? S.risk.map((a) => {
          const [ico, word] = LV[a.level] || LV.warning;
          return h("div", { class: `alert ${a.level}` },
            h("span", { class: "ico", "aria-hidden": "true" }, ico),
            h("div", null, h("div", { class: "t" }, `${word} · ${friendlyAlertText(a.title)}`),
              h("div", { class: "b" }, friendlyAlertText(a.body))));
        })
      : h("p", { class: "calm-note" }, "지금은 주의·경고 기준을 벗어난 항목이 없어요. 평소 규칙대로 편하게 이어가면 돼요."),
    (S.risk_rules || []).length
      ? h("details", { class: "mini-details" },
          h("summary", null, "점검 기준 보기 (언제 입금을 멈추고 다시 보나요?)"),
          h("ol", null, friendlyRiskRuleList().map((r) => h("li", null, r))))
      : null);
}

/* --------------------------------------------------------------- positions */
function renderPositions() {
  const a = S.account;
  $("#pos-sub").textContent = a.positions.length ? `${a.positions.length}종목 보유 중 · 평균 매수가 기준` : "보유 중인 종목이 없어요";
  if (!a.positions.length && !a.trips.length) {
    mount($("#pos-body"), h("p", { class: "muted", style: "margin:0;font-size:13px" },
      "아직 보유 기록이 없어요. ‘매매 기록·차트’ 탭에 체결 내역을 적으면 손익과 보유 기간이 여기에 정리돼요."));
    return;
  }
  const rows = a.positions.map((p) => h("tr", null,
    h("td", { class: "mono" }, h("b", null, p.ticker)),
    h("td", { class: "r" }, qtyFmt(p.qty)),
    h("td", { class: "r" }, usd(p.avg_cost)),
    h("td", { class: "r" }, usd(p.price)),
    h("td", { class: `r ${cls(p.pnl)}` }, arw(p.pnl) + pct(p.pnl_pct)),
    h("td", { class: "r" }, p.weight == null ? "—" : pctAbs(p.weight, 0)),
    h("td", { class: "r muted" }, `${md(p.opened)} (${daysSince(p.opened)}일)`)));
  const trips = a.trips.length ? [
    h("h3", { class: "eyebrow", style: "margin:16px 0 6px" }, "최근 전량 매도한 종목"),
    table([["종목"], ["보유 기간"], ["확정 손익", 1]], a.trips.slice(0, 6).map((t) => h("tr", null,
      h("td", { class: "mono" }, t.ticker),
      h("td", { class: "muted" }, `${md(t.opened)} → ${md(t.closed)}`),
      h("td", { class: `r ${cls(t.gain)}` }, arw(t.gain) + usd(t.gain))))),
  ] : null;
  mount($("#pos-body"),
    rows.length ? table([["종목"], ["수량", 1], ["평균가", 1], ["현재가", 1], ["수익률", 1], ["비중", 1], ["시작일", 1]], rows)
      : h("p", { class: "muted", style: "margin:0;font-size:13px" }, "지금 보유 중인 종목은 없어요."),
    trips);
}

/* ------------------------------------------------------------- allocation */
function renderAlloc() {
  const route = S.finviz_switch;
  if (!route || (route.mode !== "desk" && route.mode !== "finviz")) {
    $("#alloc-sub").textContent = "잠시 확인 중";
    mount($("#alloc-body"), h("p", { class: "muted" }, "시장 전환 자료를 확인하면 목표 비중을 보여 드려요. 현재 보유 비중은 위 ‘내 보유 종목’에서 볼 수 있어요."));
    return;
  }
  const rows = new Map();
  S.targets.forEach((r) => rows.set(r.ticker, { tk: r.ticker, tgt: r.weight, cur: 0 }));
  S.account.positions.forEach((p) => {
    const row = rows.get(p.ticker) || { tk: p.ticker, tgt: 0, cur: 0 };
    row.cur = p.weight || 0;
    rows.set(p.ticker, row);
  });
  const list = [...rows.values()].sort((a, b) => b.tgt - a.tgt || b.cur - a.cur);
  const eq = S.account.market_value + Math.max(S.account.cash, 0);
  const cashNow = eq > 0 ? Math.max(S.account.cash, 0) / eq : 0;
  if (S.cash_target > 0.005 || cashNow > 0.005) list.push({ tk: "현금", tgt: S.cash_target, cur: cashNow });
  const max = Math.max(0.1, ...list.map((r) => Math.max(r.tgt, r.cur))) * 1.08;
  $("#alloc-sub").textContent = `가로 기준 최대 ${Math.round(max * 100)}%`;
  mount($("#alloc-body"), list.length ? list.map((r) =>
    h("div", { class: "alloc-row", title: `지금 ${pctAbs(r.cur)} · 목표 ${pctAbs(r.tgt)}` },
      h("span", { class: "tk" }, r.tk),
      h("div", { class: "track" },
        h("div", { class: "cur", style: `width:${(r.cur / max) * 100}%` }),
        h("div", { class: "tgt", style: `left:calc(${(r.tgt / max) * 100}% - 1px)` })),
      h("span", { class: "nums" }, "지금 ", h("b", null, pctAbs(r.cur, 0)), " → ", h("b", null, pctAbs(r.tgt, 0)))))
    : h("p", { class: "muted" }, "보여 드릴 목표 비중이 아직 없어요."));
}

/* ---------------------------------------------------------------- ranking */
function table(head, rows) {
  return h("div", { class: "table-wrap" }, h("table", null,
    h("thead", null, h("tr", null, head.map(([t, r]) => h("th", { class: r ? "r" : null }, t)))),
    h("tbody", null, rows)));
}
function renderRank() {
  const rows = S.rankings.map((r) => h("tr", { class: r.rank === 7 || r.rank === 12 ? "cutline" : null },
    h("td", { class: "num" }, r.rank),
    h("td", { class: "mono" }, h("b", null, r.ticker)),
    h("td", { class: `r ${cls(r.score)}` }, pct(r.score, 0)),
    h("td", { class: `r muted ${cls(r.mom120)}` }, pct(r.mom120, 0)),
    h("td", { class: "r" }, pctAbs(r.time_weight)),
    h("td", null, h("span", {
      class: r.semis ? "tag semi" : "tag",
      title: `비중 한도 섹터: ${r.sector}${r.semis ? ` · 반도체 합계 ${capPct("semis_cap")} 한도 포함` : ""}`,
    }, r.detail || r.sector)),
    h("td", null,
      r.in_target ? h("span", { class: "tag in" }, "7종목 선정")
        : r.rank <= 7 ? h("span", { class: "tag", title: "기존 보유 종목이 12위 안이라 아직 빈자리가 없어요" }, "대기 중") : null,
      r.rank === 7 ? h("span", { class: "cut-label" }, "— 7위(신규 기준)") : null,
      r.rank === 12 ? h("span", { class: "cut-label" }, "— 12위(유지선)") : null)));
  mount($("#rank-body"),
    table([["순위"], ["종목"], ["60일 강세 점수", 1], ["6개월 수익(참고)", 1], ["TIME 비중", 1], ["세부 분야"], ["상태"]], rows),
    h("p", { class: "card-foot-note" },
      "매주 첫 미국 거래일에 기존 7종목 중 12위 안이면 그대로 들고 가고, 빈자리는 60일 강세 점수(시장 흐름을 뺀 종목 자체 수익)가 높은 순으로 채워요. ",
      `한 종목 최대 ${capPct("stock_cap")}, 같은 섹터 ${capPct("sector_cap")}, 반도체 합계(점선 표시)는 ${capPct("semis_cap")}까지만 담아요. 분야에 마우스를 올리면 한도 계산용 섹터를 볼 수 있어요.`));
}

/* ----------------------------------------------------------- finviz 30-40-175 */
function renderFinvizLab() {
  const host = $("#finviz-lab");
  const paper = S.finviz_trend_paper;
  const score = S.finviz_score;
  host.hidden = !paper;
  if (!paper) { mount(host); return; }

  const source = { research_reconstruction: "당시 자료로 복원", finviz_sip_close: "월말 종가 자동 저장" }[paper.source];
  const modeText = { desk: "TIME 주간 7종목", finviz: "대피 바스켓(30·40·175)", blocked: "신호 확인 대기" }[paper.mode] || paper.mode;
  const targets = paper.new_targets.map((r) => `${r.ticker} ${pctAbs(r.weight, 0)}`);
  if (paper.new_cash_target > 0.0005) targets.push(`달러 현금 ${pctAbs(paper.new_cash_target, 0)}`);
  const symbols = paper.mode === "finviz" ? targets : (paper.effective_date ? (paper.basket_symbols.length ? paper.basket_symbols : ["달러 현금 100%"]) : []);

  let scoreContent = h("p", { class: "muted" }, "아직 월별 성적 비교 자료가 없어요.");
  let reviewReady = false;
  if (score?.error) {
    scoreContent = h("p", { class: "err" }, score.error);
  } else if (score) {
    const need = score.review_after || 3;
    const closed = score.closed || 0;
    reviewReady = closed >= need;
    const pctDone = Math.min(100, Math.round((closed / need) * 100));
    const statusLine = closed === 0
      ? `${score.forward_from} 바스켓부터 매달 성적을 비교해요 (완료 0/${need}개월)`
      : reviewReady
        ? `${need}개월 기록이 다 쌓였어요! 주문 바스켓을 바꿀지 검토해 볼 시점이에요.`
        : `매달 실전 성적을 쌓고 있어요 (완료 ${closed}/${need}개월)`;
    const shown = [...(score.months || [])].reverse().find((m) => m.returns);
    scoreContent = h("div", null,
      h("div", { class: "ui-ctl-label" }, "자동 성적 비교 (30·40·175 vs 지금 바스켓)"),
      h("p", null, statusLine),
      h("div", { class: "progress-bar", "aria-hidden": "true" }, h("i", { style: `width:${pctDone}%` })),
      closed > 0 ? h("p", null,
        `완료된 ${closed}개월 누적 · 대안 `, h("b", { class: `mono ${cls(score.total.sma30_40_175)}` }, pct(score.total.sma30_40_175)),
        " vs 지금 ", h("b", { class: `mono ${cls(score.total.current)}` }, pct(score.total.current)),
        ` · 대안이 앞선 달 ${score.wins}/${closed}개월 (실제 대피 ${score.evacuation_months}개월)`) : null,
      shown ? h("p", null,
        `${shown.month} 바스켓${shown.forward ? "" : " (참고용 · 판정 제외)"} · ${shown.status} (~${md(shown.end)}) · 대안 `,
        h("b", { class: `mono ${cls(shown.returns.sma30_40_175)}` }, pct(shown.returns.sma30_40_175)),
        " vs 지금 ", h("b", { class: `mono ${cls(shown.returns.current)}` }, pct(shown.returns.current))) : null);
  }

  mount(host,
    h("header", null,
      h("h2", null, "대안 대피 바스켓 실험 (30·40·175일선)"),
      h("span", { class: "sub" }, "추세 조건을 더한 후보 바스켓이 지금 바스켓보다 나은지 매달 자동으로 채점하고 있어요"),
      h("div", { class: "right" },
        h("span", { class: reviewReady ? "status-pill is-accent" : "status-pill" },
          reviewReady ? "교체 검토 시점" : "참고용 · 주문 미반영"))),
    h("div", { class: "lab-grid" },
      h("div", { class: "lab-box" },
        h("div", { class: "ui-ctl-label" }, "현재 모의 신호"),
        h("p", null, "다음 개장 기준 ", h("b", null, modeText), ` · 기준일 ${md(paper.signal_date)}`),
        paper.effective_date ? h("p", null, `이달 명단 기준 ${md(paper.basket_signal_date)}${source ? ` (${source})` : ""}`) : null,
        symbols.length ? h("div", { class: "basket-chips" }, symbols.map((t) => h("span", { class: "tag" }, t))) : null,
        (paper.mode === "blocked" || paper.basket_issue) ? h("p", { class: "muted" }, paper.mode === "blocked" ? paper.reason : paper.basket_issue) : null,
        paper.record_error ? h("p", { class: "err", role: "status" }, paper.record_error) : null),
      h("div", { class: "lab-box" }, scoreContent)));
}

/* ------------------------------------------------------------------ charts */
function niceTicks(lo, hi, count = 6) {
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
  const compact = W < 560;
  const endLabels = cfg.endLabels && !compact;
  const H = compact ? Math.min(cfg.height || 300, 240) : cfg.height || 300;
  const m = { l: compact ? 48 : 58, r: endLabels ? 132 : 14, t: endLabels ? 24 : 12, b: 28 };
  const n = cfg.dates.length;
  const xs = (i) => m.l + (n <= 1 ? 0 : (i * (W - m.l - m.r)) / (n - 1));
  let lo = Infinity, hi = -Infinity;
  for (const s of cfg.series) for (const v of s.values) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const mk of cfg.markers || []) if (mk.value != null) { lo = Math.min(lo, mk.value); hi = Math.max(hi, mk.value); }
  if (!isFinite(lo)) { mount(host, h("p", { class: "muted" }, cfg.empty || "아직 표시할 자료가 없어요.")); return; }
  if (compact && cfg.series.filter((s) => !s.context).length > 1) {
    host.appendChild(h("div", { class: "legend chart-legend" }, cfg.series.filter((s) => !s.context).map((s) => {
      const last = [...s.values].reverse().find((v) => v != null);
      return h("span", null, swatch(s.color), `${s.label} ${last == null ? "" : cfg.fmtTip(last)}`);
    })));
  }
  const padv = (hi - lo) * 0.06 || Math.abs(hi) * 0.05 || 1;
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
      if (i % every === 0 || i === n - 1)
        text(axis, { x: xs(i), y: H - 8, "text-anchor": i === 0 ? "start" : i === n - 1 ? "end" : "middle" }, md(d));
    });
  } else {
    let lastMonth = "";
    cfg.dates.forEach((d, i) => {
      const mo = d.slice(0, 7);
      if (mo === lastMonth) return;
      lastMonth = mo;
      if (i === 0 || (xs(i) > m.l + 22 && xs(i) < W - m.r - 10))
        text(axis, { x: xs(i), y: H - 8, "text-anchor": i === 0 ? "start" : "middle" }, `${+d.slice(5, 7)}월`);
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
    svg("path", { d, fill: "none", style: `stroke:${s.color};stroke-width:${s.width || 2};stroke-linejoin:round;stroke-linecap:round` }, root);
  }
  const main = cfg.series.filter((s) => !s.context);
  if (endLabels) {
    const labels = main.map((s) => {
      let i = s.values.length - 1;
      while (i > 0 && s.values[i] == null) i--;
      return { s, v: s.values[i], x: xs(i), y: ys(s.values[i]) };
    }).sort((a, b) => a.y - b.y);
    for (const L of labels) L.y = Math.max(m.t + 6, Math.min(H - m.b - 18, L.y));
    for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 30) labels[i].y = labels[i - 1].y + 30;
    for (const L of labels) {
      svg("circle", { cx: L.x, cy: ys(L.v), r: 3.5, style: `fill:${L.s.color};stroke:var(--surface);stroke-width:2` }, root);
      text(root, { class: "endlabel", x: W - m.r + 12, y: L.y - 2, style: "fill:var(--ink)" }, L.s.label);
      text(root, { class: "endlabel", x: W - m.r + 12, y: L.y + 13, style: "fill:var(--ink-2)" }, cfg.fmtTip(L.v));
    }
  }
  const idx = new Map(cfg.dates.map((d, i) => [d, i]));
  for (const mk of cfg.markers || []) {
    const i = idx.get(mk.date);
    if (i == null || mk.value == null) continue;
    const x = xs(i), y = ys(mk.value), s = 7;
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
    tip.style.left = Math.min(W - tw - 4, Math.max(0, x > W * 0.6 ? x - tw - 14 : x + 14)) + "px";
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

function renderModel() {
  const ser = S.model.series, st = S.model.stats;
  const kpi = (label, value, sub, klass = "") => h("div", { class: "ui-kpi" },
    h("div", { class: "ui-kpi-label" }, label),
    h("div", { class: `ui-kpi-value ${klass}` }, value),
    h("div", { class: "ui-kpi-sub" }, sub));
  mount($("#model-kpis"),
    kpi(`TIME 7종목 모의 수익 (${md(S.model.start)} 이후)`, pct(st.total),
      `같은 기간 TIME ETF ${pct(S.model.etf_total)} (${md(S.model.etf_through)}까지)`, cls(st.total)),
    kpi("지금 고점 대비 떨어진 폭", st.dd_now > -0.0005 ? "고점 부근" : pct(st.dd_now),
      `올해 가장 크게 빠졌을 때 ${pct(st.mdd)}`, st.dd_now < -0.15 ? "down" : ""),
    kpi("최근 20거래일 ETF 대비", S.model.vs_etf_20d == null ? "—" : pct(S.model.vs_etf_20d) + "p",
      "TIME ETF보다 최근 한 달간 얼마나 앞서거나 뒤졌는지 봐요", cls(S.model.vs_etf_20d)));

  const series = [
    { label: "TIME 7종목 모의", values: ser.model, color: "var(--s-strategy)" },
    { label: "TIME ETF", values: ser.etf, color: "var(--s-etf)" },
  ];
  $("#model-sub").textContent = `${md(S.model.start)}부터 원화 누적 수익률 (과거 시뮬레이션 · 실제 내 계좌와 구분해요)`;
  const host = $("#model-chart");
  if (tableMode.model) {
    tableView(host, S.model.dates, series.map((s) => ({ label: s.label, values: s.values, fmt: (v) => pct(v / 100 - 1) })));
    return;
  }
  lineChart(host, {
    dates: S.model.dates, series, fmtY: (v) => pct(v / 100 - 1, 0), fmtTip: (v) => pct(v / 100 - 1),
    endLabels: true, baseline: 100, height: 290, aria: "TIME 7종목 과거 모의 성과와 TIME ETF 비교",
  });
}

function renderResearchComparison() {
  const host = $("#research-comparison");
  const data = S.research_comparison;
  host.hidden = !data?.rows?.length;
  if (host.hidden) { mount(host); return; }
  const labelMap = {
    "재무 강화 FINVIZ 전환": "지금 전환 전략 (재무 강화 대피)",
    "30·40·175 FINVIZ 후보": "대안 실험 (30·40·175일선 대피)",
    "기존 FINVIZ 전환": "예전 FINVIZ 전환",
    "대피 때 달러 현금": "대피할 때 현금만 들고 있기",
    "주간 모델만": "전환 없이 TIME 7종목만",
    "TIME": "TIME ETF 그대로 보유",
    "KoAct": "KoAct ETF 그대로 보유",
  };
  const rows = data.rows.map((r) => h("tr", null,
    h("td", null, labelMap[r.label] || r.label),
    h("td", { class: `r ${cls(r.ytd)}` }, pct(r.ytd, 1)),
    h("td", { class: `r ${cls(r.h2)}` }, pct(r.h2, 1))));
  mount(host,
    h("h3", null, "전환 전략 vs ETF 과거 성과 비교 (원화)"),
    h("p", null, `과거 자료로 계산한 참고 수치예요. 미국 ${md(data.through_us)} · 한국 ${md(data.through_krx)} 종가 기준, 매매 비용 0.1%를 반영했어요.`),
    table([["전략 · ETF"], ["연초 이후", 1], ["7월 이후", 1]], rows),
    data.note ? h("p", null, "참고: 전환 전략의 이익은 아직 진행 중인 10/13 대피 구간(+22.6%)에서 주로 나왔고, 앞선 대피 4번은 합쳐 −6.5%였어요.") : null);
}

function renderPrice() {
  const tks = Object.keys(S.series);
  if (!priceTicker || !S.series[priceTicker]) priceTicker = (S.targets[0] && S.targets[0].ticker) || tks[0];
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
    h("span", null, tri("var(--s-account)", "var(--s-account)"), "내 매수(▲)·매도(▼)"),
    h("span", null, tri("var(--surface)", "var(--s-strategy)"), "전략 편입·편출"));
  const s = S.series[priceTicker];
  if (!s) { mount($("#price-chart"), h("p", { class: "muted" }, "표시할 종목이 아직 없어요.")); return; }
  $("#price-title").textContent = `${priceTicker} 주가 차트`;
  const markers = s.marks.map((mk) => {
    const me = mk.kind.startsWith("me_"), buy = mk.kind.endsWith("buy");
    return {
      date: mk.date, value: mk.price, shape: buy ? "up" : "down",
      fill: me ? "var(--s-account)" : "var(--surface)", stroke: me ? "var(--s-account)" : "var(--s-strategy)",
      label: `${me ? "내" : "전략"} ${buy ? "매수" : "매도"}${mk.qty ? ` ${qtyFmt(mk.qty)}주` : ""} @ ${usd(mk.price)}`,
    };
  });
  lineChart($("#price-chart"), {
    dates: s.dates, series: [{ label: priceTicker, values: s.close, color: "var(--ink-2)", width: 1.8 }],
    markers, fmtY: (v) => usd(v, v < 20 ? 2 : 0), fmtTip: (v) => usd(v), height: 270, aria: `${priceTicker} 종가와 매매 시점`,
  });
}

function renderAccount() {
  const hs = S.account.history, host = $("#account-chart");
  if (!hs.dates.length) {
    mount(host, h("p", { class: "muted" }, "입금이나 매수를 기록하면 내 계좌 평가액이 날짜별로 어떻게 변하는지 그래프로 보여 드려요."));
    return;
  }
  if (tableMode.account) {
    tableView(host, hs.dates, [{ label: "평가액(원)", values: hs.krw, fmt: krw }, { label: "평가액($)", values: hs.usd, fmt: (v) => usd(v) }]);
    return;
  }
  lineChart(host, {
    dates: hs.dates, series: [{ label: "내 계좌", values: hs.krw, color: "var(--s-account)" }],
    fmtY: krwShort, fmtTip: krw, height: 240, aria: "내 계좌 원화 평가액 추이",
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
  const tickers = new Set([...S.targets.map((r) => r.ticker), ...S.rankings.map((r) => r.ticker), ...S.account.positions.map((p) => p.ticker)]);
  mount($("#tickers"), [...tickers].map((t) => h("option", { value: t })));
  const f = $("#jform");
  if (!f.date.value) f.date.value = S.session.date;
  if (!S.journal.length) {
    mount($("#journal-body"), h("p", { class: "muted", style: "margin:4px 0 0;font-size:13px" },
      "아직 적은 기록이 없어요. 증권 계좌에 있는 달러 예수금을 먼저 ‘입금’으로 적어 두면 주문 수량과 수익률이 정확하게 계산돼요."));
    return;
  }
  const rows = S.journal.map((e) => {
    const trade = e.type === "buy" || e.type === "sell";
    const del = h("button", { class: "linkbtn", type: "button" }, "삭제");
    del.addEventListener("click", async () => {
      if (del.dataset.armed !== "1") {
        del.dataset.armed = "1"; del.textContent = "한 번 더 누르면 삭제"; del.classList.add("down");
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
    h("p", null, h("b", null, "SOXX 100일선 전환 전략: "),
      "전날 미국장 SOXX 종가가 100일 평균 아래면 월초 FINVIZ 대피 바스켓으로 옮겨요. 유동비율 1.5 초과·부채비율 0.5 미만 조건을 통과한 종목 중 월말 거래량이 가장 많이 뛴 최대 7개를 담고, 빈자리는 달러 현금으로 둬요. SOXX가 100일 평균을 되찾으면 다음 개장 때 TIME 주간 전략으로 돌아와요."),
    h("p", null, h("b", null, "TIME 주간 7종목 규칙: "),
      "TIME 펀드가 들고 있는 미국 종목 중 최근 60거래일 잔차 모멘텀(시장 QQQ 흐름을 뺀 종목 자체 수익, 2026-11-21부터 적용 · 이전은 120일 수익률)이 높은 7개를 골라요. 기존 종목은 12위 안이면 유지하고 빈자리만 채워요. ",
      `비중은 TIME 비중을 따르되 한 종목 최대 ${capPct("stock_cap")}, 같은 섹터 ${capPct("sector_cap")}, 반도체 합계(미분류 포함) ${capPct("semis_cap")} 한도를 걸어요(반도체는 2026-10-10에 60%→50% 조정). 한도를 넘겨 남은 몫은 현금으로 둬요.`),
    h("p", null, h("b", null, `과거 모의 성과 주의사항 (${md(S.model.start)} 이후 · 원화 · 수수료 0원 · 개장가 가정): `),
      `7종목 모의 ${pct(st.total)}(최대 하락폭 ${pct(st.mdd)}), TIME ETF ${pct(S.model.etf_total)}. `,
      "과거 성과가 좋았던 규칙을 801개 중에서 골랐고(#774 · 반도체 60%), 반도체 50%도 20개를 더 비교해 고른 값이라 실제보다 유리하게 보일 수 있어요. 2023~2025년 수익은 #774 기준 TIME ETF의 0.9~1.1배였고, 미래 수익을 보장하지 않아요."),
    h("p", null, h("b", null, "자료 출처: "),
      "검증된 TIME 운용사 PDF와 Yahoo Finance 일별·1분 시세를 써요. 장전·장후 시세는 조금 지연될 수 있고, 실제 주문은 증권사에서 직접 넣어 주세요. ",
      `화면 만든 시각 ${S.generated_at} (한국시간)`));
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
  const up = $("#btn-update");
  up.addEventListener("click", async () => {
    if (up.dataset.armed !== "1") {
      up.dataset.armed = "1"; up.textContent = "한 번 더 누르면 시작해요";
      setTimeout(() => { up.dataset.armed = ""; up.textContent = "펀드 자료 받기"; }, 4000);
      return;
    }
    up.disabled = true; up.textContent = "자료 받는 중… (1~3분)";
    try {
      const r = await post("/api/update-data");
      S = r.state; render();
      toast(r.briefing.ok ? "펀드 보유 내역과 브리핑을 새로 받았어요" : "브리핑을 갱신하지 못했어요. " + (r.briefing.log || []).slice(-1)[0]);
    } catch (e) { toast(e.message); }
    finally { up.disabled = false; up.dataset.armed = ""; up.textContent = "펀드 자료 받기"; }
  });
  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("desk-theme", next); } catch (_) { /* storage unavailable */ }
    if (S) { renderModel(); renderPrice(); renderAccount(); }
    window.dispatchEvent(new CustomEvent("desk:theme", { detail: next }));
  });
  $("#model-table").addEventListener("click", (e) => { tableMode.model = !tableMode.model; e.target.textContent = tableMode.model ? "차트로 보기" : "표로 보기"; renderModel(); });
  $("#acct-table").addEventListener("click", (e) => { tableMode.account = !tableMode.account; e.target.textContent = tableMode.account ? "차트로 보기" : "표로 보기"; renderAccount(); });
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
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (S) { renderModel(); renderPrice(); renderAccount(); } }, 150); });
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
    if (name === "records") { renderAccount(); renderPrice(); bindSectionSpy($("#records-nav")); }
    if (name === "lab") { renderModel(); bindSectionSpy($("#lab-nav")); }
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
