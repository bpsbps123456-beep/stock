"use strict";
/* 실적 뒤 흐름(§15) — renders /api/erules. 2026-12-08 실전 계좌 수익 검증을 통과한 3개 규칙(매수 K1, 추격 주의 X1·X3)만
   추적한다. 진입일(반응 6거래일째) 정규장 시가 기준 실제 수익률(절대 수익)을 우선 보고, SPY 대비와 같은 날 동료 대비를 함께
   표시한다. 관찰용 화면이다: 매수 추천·목표 비중·주문 수량이 없다. 상승 = red(up), 하락 = blue(down). */

const ER = { data: null, request: 0, onlyMatched: true, onlyAI: false, caseFilter: "all", caseStatus: "open" };
const ER_STATE = { building: ["기록 쌓는 중", ""], holding: ["유지 중", "up"], alarm: ["경보 · 중단", "down"] };
const ER_SIDE = { buy: "매수 후보", avoid: "추격 주의" };
const ER_SRC = { sec: "SEC 공시", nasdaq: "나스닥", yf: "야후" };

const ER_COND_EASY = {
  "실적날 거래량이 직전 50거래일 평균의 3배 이상": "실적날 거래량이 평소(50일 평균)보다 3배 넘게 터짐",
  "나스닥 업종 Industrials": "산업재 (Industrials 업종)",
  "나스닥 업종 Finance": "금융주 (Finance 업종)",
  "EPS 서프라이즈 +3~15%": "주당순이익(EPS)이 예상보다 3~15% 잘 나옴",
  "반응 뒤 5거래일 SPY 대비 −3% 이하": "실적 뒤 5거래일 동안 시장(SPY)보다 3% 이상 밀림",
  "반응 뒤 5거래일 SPY 대비 +3% 이상": "실적 뒤 5거래일 동안 시장(SPY)보다 3% 이상 더 오름",
  "실적날 상승이 평소 하루 변동의 3배 이상": "실적날 평소 변동폭의 3배 넘게 급등",
  "+3% 이상 갭 상승 뒤 장중 +1% 더 오름": "장 시작 때 3% 넘게 뛰고 장중에도 1% 더 오름",
};
const ER_ENTRY_EASY = {
  "반응 6거래일째 정규장 시가(5일 뒤 종가를 보고 다음 날)": "실적 5거래일 흐름 확인 후 다음 날 시가",
};
const ER_HORIZON_EASY = {
  "반응일 +25거래일 종가까지(약 19거래일 보유)": "약 한 달 보유 (실적 후 25거래일 종가)",
  "다음 실적 반응일 전날 종가까지": "다음 분기 실적 발표 직전까지",
  "반응일 +25거래일 종가까지": "실적 후 25거래일 종가까지",
};
const ER_AVOID_WHY = {
  X1: "실적날 급등한 산업재예요. 실전에서도 66%가 손실(평균 −3.7%)이라 따라 사면 불리했어요.",
  X3: "실적 뒤 5일간 더 뛴 금융주예요. 실전에서 78%가 손실(평균 −4.4%)이라 추격 매수를 피하는 쪽이 유리했어요.",
};

const erPct = (v, d = 1) => (v == null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}%`);
const erRate = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const erTime = (s) => (s ? new Date(s).toLocaleString("ko-KR", { timeZone: "Asia/Seoul", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }) : "—");

async function erLoad(refresh = false) {
  const seq = ++ER.request;
  const btn = $("#er-refresh");
  if (btn) { btn.disabled = true; btn.textContent = refresh ? "새로 받는 중… (1~2분)" : "불러오는 중…"; }
  try {
    const data = await api("/api/erules" + (refresh ? "?refresh=1" : ""));
    if (seq !== ER.request) return;
    ER.data = data;
    erRender();
    if (refresh) toast("실적 달력과 주가를 새로 받아 실제 수익률까지 채점했어요");
  } catch (error) {
    if (seq !== ER.request) return;
    const box = h("div", { class: "er-error", role: "alert" },
      "실적 자료를 불러오지 못했어요: " + error.message,
      h("button", { class: "btn", type: "button", onclick: () => erLoad() }, "다시 불러오기"));
    if (ER.data) { erRender(); $("#erules-view").prepend(box); }
    else mount($("#erules-view"), box);
  }
}

function erChip(state, n, need) {
  const [label, tone] = ER_STATE[state] || [state, ""];
  return h("span", { class: `er-chip ${tone} s-${state}` }, state === "building" ? `${label} ${n}/${need}` : label);
}

function erCard(r, need) {
  const lv = r.live;
  const buy = r.side === "buy";
  const hasRaw = lv.all_raw_mean != null;
  const rawMean = lv.all_raw_mean;
  const rawMedian = lv.all_raw_median;
  const rawWin = lv.all_raw_win;
  const lossRate = rawWin == null ? null : 1 - rawWin;

  const verdict = lv.state === "alarm"
    ? (buy
      ? "확정 사례에서 실제 수익이 기대에 못 미쳤어요. 장세가 바뀐 신호라 이 규칙은 잠시 멈춰요."
      : "피하라고 한 종목들이 실제로 절반 넘게 돈을 벌었어요. 이 주의 규칙은 잠시 멈춰요.")
    : lv.state === "holding"
      ? (buy ? "실제 계좌 수익 기준으로 플러스 흐름이 이어지고 있어요." : "실제로 손실 비율이 높아 추격 매수를 막아 주는 효과가 유지되고 있어요.")
      : `확정(종료) 사례가 ${need}건 모이면 경보 여부를 판정해요 (지금 진행 중 ${r.open.length}건 평가 반영).`;

  const meanTone = rawMean == null ? "" : cls(rawMean);
  const rateTone = rawWin == null ? "" : (buy ? cls(rawWin - 0.5) : cls(0.5 - rawWin));
  const x = r.research, [q1, q2, q3] = x.seasons;

  return h("section", { class: `card er-rule side-${r.side} st-${lv.state} is-core` },
    h("header", {},
      h("span", { class: "er-code" }, r.code),
      h("h3", {}, r.label),
      h("span", { class: `er-side ${r.side}` }, ER_SIDE[r.side]),
      erChip(lv.state, lv.n, need)),
    h("ul", { class: "er-cond" }, r.conditions.map((c) => h("li", {}, ER_COND_EASY[c] || c))),
    h("p", { class: "er-timing" },
      `진입: ${ER_ENTRY_EASY[r.entry] || r.entry} · 기간: ${ER_HORIZON_EASY[r.horizon] || r.horizon}`),
    h("div", { class: "er-live" },
      h("div", {},
        h("div", { class: "eyebrow" }, "실제 수익 평균"),
        h("strong", { class: meanTone }, hasRaw ? erPct(rawMean) : "—"),
        h("p", {}, hasRaw
          ? `중간값 ${erPct(rawMedian)}${lv.raw_mean != null ? ` · 종료 ${erPct(lv.raw_mean)}` : ""}`
          : "재갱신 후 표시돼요")),
      h("div", {},
        h("div", { class: "eyebrow" }, buy ? "수익 난 비율" : "손실 난 비율"),
        h("strong", { class: rateTone }, buy ? erRate(rawWin) : erRate(lossRate)),
        h("p", {}, `전체 ${lv.all_n ?? 0}건 기준 (종료 ${lv.n} · 진행 ${r.open.length})`)),
      h("div", {},
        h("div", { class: "eyebrow" }, "동료 대비"),
        h("strong", { class: cls(lv.peer_median) }, erPct(lv.peer_median)),
        h("p", {}, `동료 이김 ${erRate(lv.peer_win)} · SPY ${erRate(lv.all_win)}`))),
    h("p", { class: `er-verdict st-${lv.state}` }, verdict),
    h("details", { class: "er-research-toggle" },
      h("summary", {}, `2026 과거 연구 성적 보기 (SPY 승률 ${erRate(x.win)} · ${x.n}건 · 중간값 ${erPct(x.median)})`),
      h("p", {},
        `2026 전체 평균 승률 ${erRate(x.base)} 대비 ${erRate(x.win)} · 분기별 1~3월 ${erRate(q1[0])} / 4~6월 ${erRate(q2[0])} / 7~9월 ${erRate(q3[0])} · `,
        `대형주만 ${erRate(x.big[0])}(${x.big[1]}건) · 2025년 참고 ${erRate(x.y2025[0])}(기준 ${erRate(x.y2025[1])})`)));
}

function erFeat(row) {
  const bits = [];
  if (row.mcap_b != null) bits.push(`시총 ${row.mcap_b >= 100 ? Math.round(row.mcap_b) : row.mcap_b.toFixed(1)}B`);
  if (row.vol_ratio != null) bits.push(`거래량 ${row.vol_ratio.toFixed(1)}배`);
  if (row.eps != null) bits.push(`EPS ${erPct(row.eps, 0)}`);
  if (row.gap != null) bits.push(`시초가 ${erPct(row.gap)}·장중 ${erPct(row.o2c)}`);
  if (row.d5_x != null) bits.push(`5일 흐름 ${erPct(row.d5_x)}`);
  if (row.vol60 != null) bits.push(`하루 변동 ${row.vol60.toFixed(1)}%`);
  return bits.join(" · ");
}

function erTicker(row) {
  return [
    h("b", { class: "mono" }, row.ticker),
    row.ai && h("span", { class: "tag", title: "AI 관련주 분류" }, row.ai),
    h("small", {}, row.name),
  ];
}

function erTable(head, rows, tall = false) {
  return h("div", { class: `er-scroll${tall ? " tall" : ""}` }, h("table", { class: "er-table" },
    h("thead", {}, h("tr", {}, head.map(([t, c]) => h("th", { class: c === true ? "er-feat" : c || null }, t)))),
    h("tbody", {}, rows)));
}

function erAvoidGroup(code, rule, list) {
  const PREVIEW = 12;
  const shown = list.slice(0, PREVIEW);
  const rest = list.slice(PREVIEW);
  const badge = (r) => h("span", {
    class: "er-tag avoid",
    title: `실적 반영일 ${md(r.reaction)} · 실제 수익 ${erPct(r.raw)} · ${erFeat(r)}`,
  }, r.ticker);

  return h("div", { class: "er-avoid-group" },
    h("div", { class: "er-avoid-head" },
      h("span", { class: "er-tag avoid" }, code),
      h("b", {}, `${rule.label} (${list.length}종목)`),
      !list.length && h("span", { class: "er-dim" }, "지금은 해당 종목이 없어요")),
    shown.length ? h("div", { class: "er-avoid-tags" }, shown.map(badge)) : null,
    rest.length
      ? h("details", { class: "er-avoid-more" },
          h("summary", {}, `나머지 ${rest.length}종목 더 보기`),
          h("div", { class: "er-avoid-tags" }, rest.map(badge)))
      : null,
    h("small", {}, ER_AVOID_WHY[code] || ""));
}

function erCore(data) {
  const c = data.core, rules = Object.fromEntries(data.rules.map((r) => [r.code, r]));
  const rows = c.entries;
  const avoidByCode = (code) => c.avoid_now.filter((r) => r.code === code);

  return h("section", { class: "card er-core" },
    h("header", {},
      h("h2", {}, `매수 후보 진입 예정 (${c.buy.join("·")})`),
      h("span", { class: "sub" }, "실적 후 5거래일 밀림을 확인한 뒤 6거래일째 미국 정규장 시작가(한국시간 23:30) 기준이에요")),
    rows.length
      ? erTable([["매수 예정일"], ["규칙", "er-rc"], ["종목", "er-tk"], ["실적 반영일"], ["실적날 SPY 대비"], ["충족 조건", true], ["2026 승률"], ["보유 기간"]],
          rows.map((row) => h("tr", { class: "er-hit" },
            h("td", {}, h("b", {}, md(row.entry_date))),
            h("td", { class: "er-rc" }, h("span", { class: "er-tag buy" }, row.code), h("small", { class: "er-dim" }, ` ${row.label}`)),
            h("td", { class: "er-tk" }, erTicker(row)),
            h("td", {}, md(row.reaction)),
            h("td", { class: cls(row.r0_x) }, erPct(row.r0_x)),
            h("td", { class: "er-feat" }, erFeat(row)),
            h("td", {}, erRate(row.research_win)),
            h("td", { class: "er-dim" }, ER_HORIZON_EASY[rules[row.code].horizon] || rules[row.code].horizon))))
      : h("p", { class: "er-empty" }, "지금은 매수 후보(K1)에 걸려 진입을 기다리는 종목이 없어요."),
    h("div", { class: "er-avoid-box" },
      h("div", { class: "eyebrow", style: "margin-bottom:4px" }, "추격 매수 주의 목록 (진행 중·예정)"),
      c.avoid.filter((code) => rules[code]).map((code) => erAvoidGroup(code, rules[code], avoidByCode(code)))),
    h("p", { class: "card-foot-note" },
      "2026-12-08 실전 계좌 수익 점검에서 손실이 크거나 효과가 사라진 5개 규칙(K2·K3·K4·K5·X2)은 정리하고, 실제 수익·방어 효과가 확인된 3개(K1·X1·X3)만 남겼어요."));
}

function erRenderCases() {
  const host = $("#er-cases-host");
  if (host && ER.data) mount(host, erCases(ER.data));
}

function erRenderRecent() {
  const host = $("#er-recent-host");
  if (host && ER.data) mount(host, erRecent(ER.data));
}

function erCases(data) {
  const statusKey = ER.caseStatus === "closed" ? "closed" : "open";
  const allRows = [];
  for (const r of data.rules) {
    for (const row of r[statusKey]) {
      allRows.push({ ...row, code: r.code, label: r.label, side: r.side });
    }
  }
  allRows.sort((a, b) => (b.entry_date || b.reaction || "").localeCompare(a.entry_date || a.reaction || ""));

  const countFor = (filter) => (filter === "all" ? allRows.length : allRows.filter((r) => r.code === filter).length);
  const openTotal = data.rules.reduce((s, r) => s + r.open.length, 0);
  const closedTotal = data.rules.reduce((s, r) => s + r.closed.length, 0);
  const visible = ER.caseFilter === "all" ? allRows : allRows.filter((r) => r.code === ER.caseFilter);

  const filters = [["all", "전체"], ...data.rules.map((r) => [r.code, `${r.code} ${r.side === "buy" ? "매수" : "주의"}`])];
  const isClosed = statusKey === "closed";

  return h("section", { class: "card" },
    h("div", { class: "er-filter-bar" },
      h("div", { class: "er-pills", role: "group", "aria-label": "규칙 필터" },
        filters.map(([key, label]) => h("button", {
          type: "button", class: `er-pill${ER.caseFilter === key ? " on" : ""}`,
          onclick: () => { ER.caseFilter = key; erRenderCases(); },
        }, label, h("small", {}, String(countFor(key)))))),
      h("div", { class: "er-seg", role: "group", "aria-label": "진행 상태 선택" },
        h("button", { type: "button", class: !isClosed ? "on" : "", onclick: () => { ER.caseStatus = "open"; erRenderCases(); } },
          `진행 중 (${openTotal})`),
        h("button", { type: "button", class: isClosed ? "on" : "", onclick: () => { ER.caseStatus = "closed"; erRenderCases(); } },
          `종료됨 (${closedTotal})`))),
    visible.length
      ? erTable([
          ["규칙", "er-rc"], ["종목", "er-tk"], ["실적 반영일"], ["진입일"], ["충족 조건", true],
          [isClosed ? "실제 수익률(확정)" : "실제 수익률(현재)"], ["SPY 대비"], ["경과"], ["시각 출처"],
        ], visible.map((row) => h("tr", { class: row.side === "buy" ? "er-hit" : "er-avoid" },
          h("td", { class: "er-rc" }, h("span", { class: `er-tag ${row.side}` }, row.code), h("small", { class: "er-dim" }, ` ${row.label}`)),
          h("td", { class: "er-tk" }, erTicker(row)),
          h("td", {}, md(row.reaction)),
          h("td", {}, md(row.entry_date)),
          h("td", { class: "er-feat" }, erFeat(row)),
          h("td", { class: cls(row.raw) }, h("b", {}, erPct(row.raw))),
          h("td", { class: cls(row.x) }, erPct(row.x)),
          h("td", {}, `${row.days ?? 0}거래일${row.capped && isClosed ? " (상한 종료)" : ""}`),
          h("td", { class: "er-dim" }, ER_SRC[row.timing] || row.timing))), true)
      : h("p", { class: "er-empty" }, isClosed ? "선택한 규칙에 종료된 사례가 아직 없어요." : "선택한 규칙에 현재 진행 중인 사례가 없어요."));
}

function erRecent(data) {
  let rows = data.recent;
  if (ER.onlyMatched) rows = rows.filter((r) => r.hits.length || r.waits.length);
  if (ER.onlyAI) rows = rows.filter((r) => r.ai);
  const seg = (label, on, set) => h("button", {
    type: "button", role: "switch", "aria-checked": String(on),
    class: `er-toggle ${on ? "on" : ""}`, onclick: set,
  }, label);
  const side = (c) => (c.startsWith("X") ? "avoid" : "buy");

  return h("section", { class: "card" },
    h("header", {},
      h("h2", {}, "최근 10거래일 실적 발표"),
      h("span", { class: "sub" }, `시총 30억 달러 이상 ${data.recent.length}건 중 ${rows.length}건 표시 중`),
      h("div", { class: "right" },
        seg("규칙에 맞은 것만", ER.onlyMatched, () => { ER.onlyMatched = !ER.onlyMatched; erRenderRecent(); }),
        seg("AI 관련주만", ER.onlyAI, () => { ER.onlyAI = !ER.onlyAI; erRenderRecent(); }))),
    rows.length
      ? erTable([["종목", "er-tk"], ["실적 반영일"], ["실적날 SPY 대비"], ["해당 규칙", "er-rc"], ["주요 수치", true]],
          rows.map((row) => h("tr", { class: row.hits.some((c) => c.startsWith("K")) ? "er-hit" : "" },
            h("td", { class: "er-tk" }, erTicker(row)),
            h("td", {}, md(row.reaction)),
            h("td", { class: cls(row.r0_x) }, erPct(row.r0_x)),
            h("td", { class: "er-rc" },
              row.hits.map((c) => h("span", { class: `er-tag ${side(c)}` }, c)),
              row.waits.map((c) => h("span", { class: "er-tag wait", title: "5일 뒤 주가나 EPS가 나오면 판정해요" }, `${c} 대기`))),
            h("td", { class: "er-feat" }, erFeat(row)))), true)
      : h("p", { class: "er-empty" }, "조건에 맞는 최근 실적 발표가 없어요."));
}

function erRender() {
  const data = ER.data, root = $("#erules-view");
  if (!data) return;
  const need = data.alarm_min_n;
  const counts = data.status_counts || {};
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));

  mount(root,
    h("section", { class: "page-heading" },
      h("div", { class: "heading-copy" },
        h("h1", {}, "실적 뒤 흐름"),
        h("p", {}, `실전 계좌 수익 검증을 통과한 3개 규칙(매수 K1 · 추격 주의 X1·X3)의 실제 수익률을 매일 자동 채점해요 (${md(data.live_start)}부터).`)),
      h("div", { class: "page-meta" },
        h("div", { class: "desk-actions" },
          h("button", { class: "btn", id: "er-refresh", type: "button", onclick: () => erLoad(true) }, "↻ 달력·주가 새로 받기")),
        h("div", { class: "chips", "aria-label": "실적 뒤 흐름 갱신 상태" },
          chip("최근 확정 종가", md(data.latest_close)),
          chip("채점 발표", `${data.events_n}건`),
          chip("갱신", erTime(data.updated_at)),
          counts.waiting ? chip("종가 대기", `${counts.waiting}건`) : null,
          data.unknown_timing?.length ? chip("시각 미상 제외", `${data.unknown_timing.length}건`) : null))),
    sectionNav("실적 뒤 흐름 구역 바로가기", [
      ["er-core", "① 오늘 진입·주의"],
      ["er-rules", "② 3개 규칙 성적표"],
      ["er-cases", "③ 진행·종료 사례"],
      ["er-recent", "④ 최근 실적 발표"],
    ]),
    data.warning && h("div", { class: "banner", role: "status" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", {}, data.warning)),

    h("section", { class: "zone", id: "er-core", "aria-label": "1단계 오늘 진입과 주의 종목" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "01"),
        h("div", {}, h("h2", {}, "오늘 챙겨볼 종목"), h("p", {}, "매수 후보(K1) 진입 예정 종목과 추격 매수를 피해야 할 종목(X1·X3)이에요."))),
      erCore(data)),

    h("section", { class: "zone", id: "er-rules", "aria-label": "2단계 3개 규칙 성적표" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "02"),
        h("div", {}, h("h2", {}, "3개 규칙 실전 성적표 (실제 수익률 우선)"),
          h("p", {}, `확정 사례가 ${need}건 이상 쌓였을 때 매수 규칙이 실제 수익을 못 내거나, 주의 규칙이 절반 넘게 수익을 내면 경보를 띄워요.`))),
      h("div", { class: "er-rules" }, data.rules.map((r) => erCard(r, need)))),

    h("section", { class: "zone", id: "er-cases", "aria-label": "3단계 진행 중과 종료 사례" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "03"),
        h("div", {}, h("h2", {}, "진행 중 · 종료 사례"),
          h("p", {}, "규칙과 진행 상태를 골라 종목별 실제 수익률과 SPY 대비 성적을 한눈에 비교해 보세요."))),
      h("div", { id: "er-cases-host" }, erCases(data))),

    h("section", { class: "zone", id: "er-recent", "aria-label": "4단계 최근 실적 발표" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step is-lab" }, "04"),
        h("div", {}, h("h2", {}, "최근 10거래일 실적 발표"),
          h("p", {}, "시총 30억 달러 이상 미국 기업들의 최근 실적 반응과 3개 규칙 충족 여부예요."))),
      h("div", { id: "er-recent-host" }, erRecent(data))),

    h("details", { class: "notes-panel" },
      h("summary", {}, "계산 방법과 경보·삭제 기준 자세히 보기"),
      h("ul", {},
        h("li", {}, data.method),
        h("li", {}, `경보 기준 (계좌 수익 우선): 확정 사례가 ${need}건 이상일 때 매수 규칙(K1)은 실제 수익 평균 0% 이하 또는 플러스 비율 50% 미만이면 경보예요. 추격 주의 규칙(X1·X3)은 실제 수익 평균 0% 초과이면서 플러스 비율 50% 초과면 경보예요.`),
        h("li", {}, "2026-12-08 규칙 정리: 10/1~12/7 실전 계좌 수익 점검에서 K2(계좌 −16.6%), K4(−11.3%·경보), K5(−4.3%), K3(중앙 −0.1%·동료 열세), X2(50:50·경보) 5개를 삭제하고, 실제 수익(+5.8%)을 낸 K1과 손실 방어 효과가 뚜렷한 X1(66% 손실)·X3(78% 손실)만 남겼어요."),
        h("li", {}, "근거 연구: data/derived/analysis/earnings_trend/rules_report.md §7 · 복기 review_2026-12-07.md · 운영 정본: docs/desk_system.md §15."),
        h("li", {}, "규칙은 후보를 거르는 참고 도구이며 수량이나 비중은 정하지 않아요."))));
}

window.addEventListener("desk:tab", (e) => {
  if (e.detail === "erules") erLoad();
});
