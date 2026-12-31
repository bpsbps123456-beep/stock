"use strict";
/* §20.2.5 • 예상 방향과 가속 종이 수익. 23분 지표, 주문, 실험 1~5의 상태는 읽거나 쓰지 않는다. */
const accelMarket = (() => {
  const funds = ["QQQ", "SOXX"];
  let fund = "QQQ", span = "nov", filter = "all", jump = false, current = null, pending;
  const section = h("section", { id: "exp-market", class: "card am-card" });
  const text = (s) => h("span", { class: "am-note" }, s);
  const dir = (n) => n > 0 ? "▲ 상승" : n < 0 ? "▼ 하락" : "보류";
  const vote = (v) => v ? `상승 ${v.up} · 하락 ${v.down}` + (v.flat ? ` · 보합 ${v.flat}` : "") : "";
  const value = (s, tone = "") => h("b", { class: "mono " + tone }, s);
  const ratio = (a, n) => n ? a + "/" + n : "미채점";
  const result = (x) => x == null ? "—" : pct(x, 2);
  const wrap = (...kids) => h("div", { class: "am-line" }, kids);
  const ctrl = (s, fn, opts = {}) => h("button", { type: "button", class: "btn", onclick: fn, ...opts }, s);
  const record = (d) => d.paper[d.paper.length - 1];
  function select(key, val) {
    if (key === "fund") fund = val;
    else span = val;
    const focus = document.activeElement?.dataset?.amChoice;
    draw(current);
    if (focus) section.querySelector('[data-am-choice="' + focus + '"]')?.focus({ preventScroll: true });
  }

  async function request() {
    if (!pending) pending = api("/api/experiments?market=1")
      .then(x => x.market).finally(() => { pending = null; });
    return pending;
  }

  async function refresh(event) {
    const btn = event.currentTarget;
    btn.disabled = true;
    try {
      const data = await request();
      if (EX.data && data) EX.data.market = data;
      draw(data);
    }
    catch (err) { draw({ issue: "시장 방향 갱신 보류 · " + err.message }); }
    finally { btn.disabled = false; }
  }

  function brief(signal) {
    const box = h("section", { class: "card am-brief", "aria-label": "가속과 시장 방향" },
      text("시장 방향 확인 중…"));
    if (!signal) return null;
    request().then(d => {
      if (!box.isConnected) return;
      if (!d?.current || d.current.decision !== signal.decision_date) {
        mount(box, text(d?.issue || "시장 방향과 가속 순위의 날짜를 확인 중입니다."));
        return;
      }
      const today = record(d);
      mount(box, h("b", {}, "시장 방향 · 미국 " + saDay(d.current.entry)),
        funds.map(f => {
          const v = d.signals[f];
          return wrap(h("b", {}, f), value(dir(v?.side), cls(v?.side)), v && text(vote(v)));
        }),
        text(d.current.past < 3 ? today?.QQQ?.note : "관찰용 · 순위 유지"),
        h("a", { class: "btn", href: "#exp", onclick: () => { jump = true; } }, "실험에서 비교 →"));
    }).catch(() => mount(box, text("시장 방향을 불러오지 못했습니다. 가속 순위는 그대로입니다.")));
    return box;
  }

  function forecast(d, f) {
    const v = d.signals[f], r = record(d)?.[f];
    return ctrl([
      wrap(h("strong", {}, f), value(dir(v?.side), cls(v?.side)), text(f === "QQQ" ? "기준" : "비교")),
      text(v ? vote(v) + "  ·  최고 상관 " + v.ranked[0].corr.toFixed(3) : r?.note || "미기록")
    ], () => select("fund", f), { class: "am-fund", "aria-pressed": String(f === fund), data: { amChoice: f } });
  }

  function evidence(d) {
    const v = d.signals[fund];
    if (!v) return null;
    const fold = h("details", { class: "exp-fold am-detail" },
      h("summary", {}, h("b", {}, fund + " 예상 근거"), text(v.ranked.slice(0, 3).map(x => x.year).join(" · ") + "년")),
      h("p", { class: "am-note" }, `개장 전 기록 ${saWhen(v.locked_at)} 한국 시각 · 연초부터 ${v.past}거래일 사용. 과거 10년 중 같은 순번의 거래일이 있는 ${v.ranked.length}개 연도를 비교했습니다. 상위 세 해의 표수는 확률이 아닙니다.`),
      table([["닮은 해"], ["당시 거래일"], ["상관", 1], ["다음 날", 1]],
        v.ranked.slice(0,3).map(row => h("tr", {},
          h("td", {}, row.year), h("td", {}, row.day),
          h("td", { class: "r mono" }, row.corr.toFixed(3)),
          h("td", { class: "r mono " + cls(row.ret) }, result(row.ret))))),
      h("p", { class: "am-note" }, "전체 연도 " + vote(v.whole) +
        " · 유사도가 낮아도 세 해가 뽑힙니다. 등락률은 정규장 종가 대비로 계산합니다."));
    return fold;
  }

  function direction(label, g, tone) {
    const rate = g.loss_rate;
    return h("article", { class: "am-split" },
      wrap(h("b", { class: tone }, label + " 예상"), text(g.signals + "일")),
      h("div", { class: "am-pair" }, text(fund + " 적중"), value(pctAbs(g.hit)), text(ratio(g.hits, g.n))),
      h("div", { class: "am-pair" }, h("strong", {}, "가속 손실"), value(pctAbs(rate)), text(ratio(g.loss, g.k_n))),
      h("div", { class: "am-track", "aria-hidden": "true" },
        rate != null && h("i", { style: "width:" + 100 * rate + "%" })),
      wrap(text("가속 평균"), value(result(g.avg), cls(g.avg)), text("중앙값 " + result(g.median))),
      wrap(text(fund + " 평균 " + result(g.etf_mean)),
        g.excess != null && text("가속 후보군 대비 초과 " + saPP(g.excess * 100, 2))));
  }

  function performance(m) {
    if (!m.base.k_n) return h("p", { class: "am-note" }, "아직 가속 청산 결과가 없습니다. 다음 거래일 시가가 확인된 뒤 같은 날끼리 비교합니다.");
    const tile = (title, a, b) => h("div", {}, text(title), value(result(a), cls(a)), text("최대 낙폭 " + result(b)));
    return h("div", { class: "am-case" },
      wrap(h("b", {}, "하락 예상일만 쉬었다면"), text("같은 " + m.base.k_n + "일 · 복리 · 비용 0%")),
      h("div", { class: "am-out" }, tile("공식 상위 3", m.full, m.full_mdd), tile("하락 예상일 현금", m.cash, m.cash_mdd),
        h("div", {}, text("공식 대비"), value(saPP(m.gap_pp, 2), cls(m.gap_pp)),
          text(`피한 손실 ${m.avoided}일 · 놓친 이익 ${m.missed}일`))));
  }

  function days(d, w) {
    const rows = d[w.source].filter(r => r.entry >= w.start && r.entry <= w.end).reverse();
    const body = h("div", { class: "am-log" });
    const selector = h("select", { "aria-label": "예상 방향 필터",
      onchange: (e) => { filter = e.target.value; show(); } },
      [["all", "전체"], ["-1", "하락 예상"], ["1", "상승 예상"], ["0", "보류·미기록"],
        ["gain", "하락 적중 · 가속 수익"]].map(([key, label]) => h("option", { value: key }, label)));
    selector.value = filter;
    function show() {
      const filtered = rows.filter(x => filter === "gain"
        ? x[fund].side === -1 && x[fund].ret < 0 && x.k3 > 0
        : filter === "all" || (x[fund].side || 0) === Number(filter));
      mount(body, filtered.length ? table([["미국 진입일"], [fund + " 예상"], ["실제 등락",1], ["가속 3개"], ["수익",1], ["상태"]],
        filtered.map(r => {
          const x = r[fund];
          return h("tr", {}, h("td", {}, r.entry), h("td", { class: cls(x.side), data: { fund } }, dir(x.side)),
            h("td", { class: "mono r " + cls(x.ret) }, result(x.ret)), h("td", {}, r.tickers.join(" · ") || "—"),
            h("td", { class: "mono r " + cls(r.k3) }, result(r.k3)),
            h("td", {}, x.note || r.status || (r.locked ? "순위만 사전 잠금" : "재현")));
        })) : text("해당하는 날이 없습니다."));
    }
    const details = h("details", { class: "exp-fold am-detail" },
      h("summary", {}, "날짜별 예상과 가속 결과"), wrap(selector, text("가속은 당일 시가에서 다음 거래일 시가까지")), body);
    details.addEventListener("toggle", () => { if (details.open) show(); });
    const down = w[fund].down;
    const insight = down.hit_closed > 0 && wrap(
      text(`${fund} 하락을 맞히고 가속 청산까지 확인한 ${down.hit_closed}일 중`),
      h("b", {}, `가속 수익 ${down.hit_gain}일`),
      down.hit_gain > 0 && ctrl("해당 날짜 보기", () => {
        selector.value = filter = "gain";
        details.open = true;
        show();
        selector.focus({ preventScroll: true });
        details.scrollIntoView({ block: "nearest" });
      }));
    return [insight, details];
  }

  function draw(d) {
    const folds = [...section.querySelectorAll("details")].map(k => k.open);
    const hdr = h("header", {}, h("div", { class: "title-group" },
      h("h2", {}, "시장 방향과 가속 상위 3"), h("span", { class: "status-pill" }, "관찰용 · 순위 유지")),
      ctrl("방향 갱신", refresh));
    const w = d?.windows?.find(x => x.key === span) || d?.windows?.[0];
    if (!w || d.issue) {
      mount(section, hdr, h("p", { class: "sa-issue" }, d?.issue || "시장 방향 자료를 기다리고 있습니다."));
      return section;
    }
    current = d;
    span = w.key;
    const m = w[fund], r = record(d), isPaper = w.source === "paper", t = d.current;
    const pick = (x) => ctrl(x.label, () => select("span", x.key),
      { class: "am-opt", "aria-pressed": String(x.key === span), data: { amChoice: x.key } });
    const note = isPaper ? "개장 전 기록 · 종가와 다음 시가를 따로 채점" : "과거 재현 · 개장 전 기록과 분리";
    const gaps = m.loss_gap_pp != null ? wrap(text("하락 예상일 − 상승 예상일"), h("b", {}, "가속 손실 빈도 " + saPP(m.loss_gap_pp)),
      text("평균 수익 차이 " + saPP(m.avg_gap_pp, 2))) : null;
    mount(section, hdr,
      d.issues.slice(0, 3).map(x => h("p", { class: "sa-issue", role: "alert" }, x)),
      d.issues.length > 3 && text("추가 확인 " + (d.issues.length - 3) + "건 · 날짜별 기록 참조"),
      wrap(h("b", {}, "미국 " + saDay(t.entry)), text(saDay(t.decision) + " 종가까지"), text("확인 " + saWhen(d.asof) + " 한국 시각")),
      h("div", { class: "am-grid", role: "group", "aria-label": "시장 지표 선택" }, funds.map(f => forecast(d, f))),
      wrap(h("b", {}, r?.tickers.join(" · ") || "가속 상위 3"), text(r?.status || "비교 대기"),
        t.past >= 3 && t.past < 20 && text("연초 표본 " + t.past + "일 · 비교 구간이 짧습니다.")),
      evidence(d),
      h("div", { class: "am-controls", role: "group", "aria-label": "시장 방향 비교 기간" }, d.windows.map(pick)),
      wrap(h("b", {}, fund, " · ", isPaper ? "사전 기록" : "2026년 재현"), text(w.start ? w.start + " ~ " + w.end : "집계 전"), text(note)),
      h("div", { class: "am-grid", "aria-live": "polite" }, direction("하락", m.down, "down"), direction("상승", m.up, "up")),
      h("div", { class: "am-notes" }, gaps,
        wrap(text(fund + " 전체 하락률 " + pctAbs(m.base.down_rate) + " (" + ratio(m.base.down, m.base.n) + ")"),
          text("하락 예상 적중률과의 차이 " + saPP(m.lift_pp)),
          text("실제 하락 포착 " + ratio(m.down.down, m.base.down)),
          m.base.flat > 0 && text("실제 보합 " + m.base.flat + "일은 적중률에서 제외"),
          m.abstain > 0 && text("보류·미기록 " + m.abstain + "일 제외"))),
      performance(m), days(d, w),
      h("p", { class: "card-foot-note" }, "ETF는 전일 종가에서 당일 종가까지, 가속은 진입일 시가에서 다음 시가까지입니다. 가속 손실은 세 종목 평균이 음수인 날입니다. 초과 수익은 같은 날 가속 후보군의 동일 비중 평균과 비교합니다. ‘현금’은 비교용 가정으로 주문과 다른 실험에는 반영하지 않습니다."));
    [...section.querySelectorAll("details")].forEach((k, i) => { if (folds[i]) k.open = true; });
    if (jump) requestAnimationFrame(() => {
      if (section.isConnected && document.body.dataset.tab === "exp") section.scrollIntoView({ block: "start" });
      jump = false;
    });
    return section;
  }
  return { draw, brief };
})();
