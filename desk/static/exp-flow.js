"use strict";
/* 23분 보조 지표. 실험 원장의 한 시간 캐시와 독립적으로, 탭이 보이는 동안만 갱신한다. */
const flow23 = (() => {
  const url = "/api/experiments/flow23";
  const live = h("div", { "aria-live": "polite" });
  const past = h("div", {});
  const replay = h("details", { class: "exp-fold flow-replay" },
    h("summary", {}, h("b", {}, "지난 장으로 연습하기"), h("span", { class: "sub" }, "IEX와 통합 시세 비교")), past);
  const review = h("div", {});
  const history = h("details", { class: "exp-fold flow-replay" },
    h("summary", {}, h("b", {}, "1위 지표 검증"), h("span", { class: "sub" }, "장중 첫 수신 기록 · 실험 4와 비교")), review);
  const root = h("section", { class: "card", id: "exp-23" },
    h("header", {}, h("div", { class: "title-group" },
      h("h2", {}, "개장 23분 흐름"), h("span", { class: "status-pill" }, "보조 지표 · 관찰용")),
      h("button", { type: "button", class: "btn", onclick: refresh }, "지표 갱신")),
    live,
    h("p", { class: "card-foot-note" }, "실험 2~4와 별개입니다. 시가와 첫 5분은 통합 시세를 씁니다. 15·23분은 IEX를 우선하고 빠진 분만 Yahoo Finance에서 확인합니다. 두 곳 모두 자료가 없으면 판정을 보류합니다. 주문은 나가지 않습니다."),
    replay, history);
  let seq = 0, timer, expiry, clock;
  const active = () => !document.hidden && document.body.dataset.tab === "exp";
  const label = (p) => p.issue ? "판정 보류" : p.early ? "조기 매도 우세" : "다음 시가 보유 우세";
  const sign = (p) => p.issue ? p.issue : saPP(p.edge_pp, 3);
  const source = (p) => p.yahoo_minutes ? "Yahoo 보완 · " + p.yahoo_minutes.join("·") + "분" : "IEX";
  const message = (s) => h("p", { class: "flow-message" }, s);
  history.addEventListener("toggle", async () => {
    if (!history.open) return;
    mount(review, message("장중에 받은 기록을 확인하고 있어요…"));
    try {
      const d = await api(url + "?history=1");
      if (!history.open || !active()) return;
      const score = (value) => h("td", { class: "r mono " + (value == null ? "" : cls(value)) },
        value == null ? "—" : pct(value, 2));
      mount(review,
        message(saDay(d.start) + "부터 판단 시간이 지난 " + d.total + "일 중 1위 신호 수신 " + d.received + "일 · 채점 " + d.scored + "일"),
        d.scored > 0 && message("더 유리한 시점 선택 " + d.correct + "일 · 두 가격 동일 " + d.ties + "일 · 수익을 낸 날 " + d.gains + "일"),
        d.scored > 0 && message("같이 채점한 날의 누적 수익률   지표 " + pct(d.cum, 2) + " · 실험 4 " + pct(d.t1, 2)
          + " · 차이 " + saPP(100 * (d.cum - d.t1), 2)),
        d.total > 0 && table([["진입일"], ["1위"], ["첫 수신 (한국)"], ["결과"], ["24분 매도", 1], ["다음 시가", 1],
          ["지표", 1], ["실험 4", 1]], d.rows.map((r) => h("tr", {},
          h("td", {}, saDay(r.entry)), h("td", {}, r.ticker || "—"),
          h("td", { class: "mono" }, r.received?.slice(11, 19) || "—"),
          h("td", {}, r.note || ((r.early ? "조기 매도" : "다음 시가") + (r.better == null ? " · 동일" : r.better ? " · 유리" : " · 불리")),
            r.unplanned && h("small", { class: "sa-sub" }, "실험 4 비율 사후 확인"),
            r.lag_min > 0 && h("small", { class: "sa-sub" }, "실험 4 " + r.lag_min + "분 전 가격")),
          score(r.sell), score(r.hold), score(r.chosen), score(r.t1)))),
        message("개장 후 24분 시가와 다음 거래일 시가를 비교한 모의 결과입니다. 비용은 0%입니다. 첫 수신 또는 가격이 없는 날은 채점에서 빠집니다. 과거 재생으로 채우지 않습니다."));
    } catch (e) { mount(review, message("대조 보류 · " + e.message)); }
  });
  function cards(d) {
    return h("div", { class: "flow-picks" }, d.picks.map((p, i) => {
      const q = d.sip?.[i], seen = d.seen?.[i], gap = d.missing?.[i];
      return h("div", { class: "flow-pick" },
        h("div", { class: "eyebrow" }, d.replay && saDay(d.entry) + " 재생 · ", p.rank + "위 · " + p.ticker,
          p.received_kst && " · " + p.received_kst.slice(11, 19) + " 수신"),
        h("b", {}, label(p)), h("strong", { class: "mono" }, sign(p)),
        p.yahoo_minutes && h("small", {}, source(p)),
        p.moves && h("small", {}, p.moves.map((x, j) => ["0~5분 ", "5~15분 ", "15~23분 "][j] + pct(x, 2)).join("  /  ")),
        q && h("small", { class: "flow-reference" }, "통합 시세 · " + label(q) + " " + sign(q)),
        gap && h("small", {}, "첫 결측 " + gap.received_kst.slice(11, 19) + " · " + gap.issue),
        d.seen && h("small", {}, seen
          ? "첫 수신 " + seen.received_kst.slice(11, 19) + " · " + source(seen) + " · " + label(seen) + " " + sign(seen)
          : "장중 수신 기록 없음"));
    }));
  }
  replay.addEventListener("toggle", async () => {
    if (!replay.open) return;
    mount(past, message("완료된 거래일의 두 시세를 대조하고 있어요…"));
    try {
      const d = await api(url + "?replay=1");
      if (d.status !== "replay") return mount(past, message(d.issue || "복기할 잠금 자료가 없습니다."));
      mount(past, message(saDay(d.entry) + " 과거 IEX 봉 재생 · 당시 실시간으로 받은 기록과 차이가 날 수 있습니다."),
        cards(d), message("표시값은 일찍 팔 때와 다음 시가까지 보유할 때의 예상 수익률 차이입니다."));
    } catch (e) { mount(past, message("복기 보류 · " + e.message)); }
  });
  function render(d) {
    clearInterval(clock);
    const title = saDay(d.entry) + " · " + (d.query || d.signal).slice(11, 19) + " 조회 → " + saHM(d.deadline) + " 만료 (한국)";
    const countdown = h("span", { class: "status-pill mono", role: "timer", "aria-live": "off" });
    const timing = d.status === "live" || d.status === "ready";
    if (timing) {
      const until = Date.parse(d.status === "live" ? d.deadline : d.query);
      const tick = () => {
        const left = Math.max(0, Math.ceil((until - Date.now()) / 1000));
        countdown.textContent = d.status === "live" ? "만료까지 " + left + "초" : left ? "조회까지 " + left + "초" : "조회 중";
        if (left === 0) clearInterval(clock);
      };
      clock = setInterval(tick, 1000);
      tick();
    }
    const phrases = {
      waiting: saHM(d.warm) + "부터 준비합니다. Windows 예약 작업이 등록된 PC에서는 탭을 닫아도 신호를 기록합니다.",
      ready: "개장 후 23번째 1분봉이 끝나면 2초 뒤부터 조회합니다.",
      unlocked: "개장 전에 확정한 상위 3종목이 없어 판단을 보류합니다.",
      blocked: "자료 확인 필요 · " + (d.issue || "판정 보류"),
      expired: "판단 시간이 지났습니다. " + saWhen(d.confirm) + " 이후 통합 시세와 비교할 수 있습니다.",
      live: "조기 매도 예상 수익률에서 다음 시가까지 보유할 때의 예상 수익률을 뺀 값입니다."
    };
    mount(live, h("div", { class: "flow-header" }, h("b", {}, title), timing && countdown,
      d.names && h("span", { class: "sub" }, d.names.map((t, i) => (i + 1) + "위 " + t).join(" · "))),
      d.status === "live" && cards(d), message(phrases[d.status]), (d.issues || []).map(message),
      d.training_gaps?.length > 0 && message("잠금 또는 가격이 없어 학습에서 빠진 기록 · " + d.training_gaps.join(", ")));
  }
  function stop() {
    ++seq;
    clearTimeout(timer);
    clearTimeout(expiry);
    clearInterval(clock);
    mount(live);
    replay.open = false;
    history.open = false;
    mount(review);
    mount(past);
  }
  async function refresh() {
    if (!active()) return stop();
    clearTimeout(timer);
    const current = ++seq;
    if (!live.childNodes.length) mount(live, message("잠금 종목과 판단 시각을 확인하고 있어요…"));
    try {
      const d = await api(url);
      if (current !== seq || !active()) return;
      const now = Math.max(Date.now(), Date.parse(d.now));
      const until = (key) => Date.parse(d[key]) - now;
      if (d.status === "live" && until("deadline") <= 0) d.status = "expired";
      render(d);
      clearTimeout(expiry);
      let ms = 60000;
      if (d.status === "live") {
        // 요청이 늦거나 끊겨도 만료된 방향이 화면에 남지 않도록 별도의 타이머를 둔다.
        expiry = setTimeout(() => {
          ++seq;
          render({ ...d, status: "expired" });
          refresh();
        }, until("deadline"));
        if (!d.picks.some((p) => p.issue)) return;
        ms = 4000;
      } else if (d.status === "ready") ms = until("query") + 150;
      else if (d.status === "waiting") ms = Math.min(600000, until("warm") + 500);
      else if (d.status === "blocked" && until("warm") <= 0 && until("deadline") > 0) ms = 5000;
      else if (d.status === "unlocked" && until("warm") <= 0) ms = 10000;
      timer = setTimeout(refresh, Math.max(500, ms));
    } catch (e) {
      if (current !== seq || !active()) return;
      clearInterval(clock);
      mount(live, message("지표 확인 보류 · " + e.message));
      timer = setTimeout(refresh, 5000);
    }
  }
  document.addEventListener("visibilitychange", () => active() ? refresh() : stop());
  return { root, refresh, stop };
})();
