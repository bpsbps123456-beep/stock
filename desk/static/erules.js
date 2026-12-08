"use strict";
/* 실적 뒤 흐름(§15) — renders /api/erules. 2026년에 강한 실적 후 조건부 규칙 8개(매수 K1~K5·회피 X1~X3)에 맞는 종목을
   자동으로 쌓고, 다음 날(또는 6거래일째) 정규장 시가 진입 기준 SPY 대비 성적을 채점한다. 관찰용 화면이다: 매수 추천·목표 비중·
   주문 수량이 없다. 상승 = red(up), 하락 = blue(down), 부호를 함께 써서 색만으로 읽지 않게 한다. */

const ER = { data: null, request: 0, onlyMatched: true, onlyAI: false, caseFilter: "core", caseStatus: "open" };
const ER_STATE = { building: ["기록 쌓는 중", ""], holding: ["유지 중", "up"], alarm: ["경보 · 중단", "down"] };
const ER_SIDE = { buy: "매수 후보", avoid: "추격 주의" };
const ER_SRC = { sec: "SEC 공시", nasdaq: "나스닥", yf: "야후" };

const ER_COND_EASY = {
  "실적날 거래량이 직전 50거래일 평균의 3배 이상": "실적날 거래량이 평소(50일 평균)보다 3배 넘게 터짐",
  "평소 하루 변동(60거래일 표준편차) 3.5% 이상": "평소 주가 움직임이 큰 편 (하루 변동성 3.5% 이상)",
  "나스닥 업종 Technology": "기술주 (Technology 업종)",
  "나스닥 업종 Industrials": "산업재 (Industrials 업종)",
  "나스닥 업종 Finance": "금융주 (Finance 업종)",
  "EPS 서프라이즈 +3~15%": "주당순이익(EPS)이 예상보다 3~15% 잘 나옴",
  "EPS 서프라이즈 +15% 이상": "주당순이익(EPS)이 예상보다 15% 넘게 깜짝 호실적",
  "반응 뒤 5거래일 SPY 대비 −3% 이하": "실적 뒤 5거래일 동안 시장(SPY)보다 3% 이상 밀림",
  "반응 뒤 5거래일 SPY 대비 +3% 이상": "실적 뒤 5거래일 동안 시장(SPY)보다 3% 이상 더 오름",
  "실적날 하락이 평소 하루 변동의 3배 이상": "실적날 평소 변동폭의 3배 넘게 크게 하락",
  "−3% 이하 갭 하락 뒤 장중 −1% 더 밀림": "장 시작 때 3% 넘게 빠지고 장중에도 1% 더 밀림",
  "발표 전날 종가가 50·200일선 모두 아래": "발표 전날 주가가 50일·200일 평균 아래에 있음",
  "사건 시점 시총 300~2,000억 달러": "시가총액 300억~2,000억 달러 대형주",
  "발표 전 60거래일 SPY 대비 +15% 이상": "발표 전 60거래일간 시장(SPY)보다 15% 넘게 강세",
  "실적날 상승이 평소 하루 변동의 3배 이상": "실적날 평소 변동폭의 3배 넘게 급등",
  "+3% 이상 갭 상승 뒤 장중 +1% 더 오름": "장 시작 때 3% 넘게 뛰고 장중에도 1% 더 오름",
  "실적날 SPY 대비 +2~8%": "실적날 시장(SPY)보다 2~8% 상승",
  "사건 시점 시총 70~300억 달러": "시가총액 70억~300억 달러 중형주",
};
const ER_ENTRY_EASY = {
  "반응 다음 날 정규장 시가": "실적 다음 날 장 시작가(시가)",
  "반응 6거래일째 정규장 시가(5일 뒤 종가를 보고 다음 날)": "실적 5거래일 흐름 확인 후 다음 날 시가",
};
const ER_HORIZON_EASY = {
  "반응일 +25거래일 종가까지(약 19거래일 보유)": "약 한 달 보유 (실적 후 25거래일 종가)",
  "반응일 +20거래일 종가까지(약 19거래일 보유)": "약 한 달 보유 (실적 후 20거래일 종가)",
  "다음 실적 반응일 전날 종가까지": "다음 분기 실적 발표 직전까지",
  "반응일 +25거래일 종가까지": "실적 후 25거래일 종가까지",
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
    if (refresh) toast("실적 달력과 주가를 새로 받아 채점했어요");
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
  const verdict = lv.state === "alarm"
    ? (r.side === "buy"
      ? "실전에서 절반 넘게 시장(SPY)에 졌어요. 장세가 바뀐 신호라 이 규칙은 잠시 멈춰요."
      : "실전에서 절반 넘게 시장(SPY)을 이겼어요. 지금은 이 주의 규칙이 안 맞는 장세예요.")
    : lv.state === "holding"
      ? "실전에서도 과거 연구와 같은 방향으로 잘 맞고 있어요."
      : `끝난 사례가 ${need}건 모이면 계속 쓸지 멈출지 판정해요.`;
  const tone = lv.win == null ? "" : (r.side === "buy" ? cls(lv.win - 0.5) : cls(0.5 - lv.win));
  const x = r.research, [q1, q2, q3] = x.seasons;

  return h("section", { class: `card er-rule side-${r.side} st-${lv.state}${r.core ? " is-core" : ""}` },
    h("header", {},
      h("span", { class: "er-code" }, r.code),
      h("h3", {}, r.label),
      h("span", { class: `er-side ${r.side}` }, ER_SIDE[r.side]),
      r.core && h("span", { class: "er-core-tag" }, "핵심"),
      erChip(lv.state, lv.n, need)),
    h("ul", { class: "er-cond" }, r.conditions.map((c) => h("li", {}, ER_COND_EASY[c] || c))),
    h("p", { class: "er-timing" },
      `진입: ${ER_ENTRY_EASY[r.entry] || r.entry} · 기간: ${ER_HORIZON_EASY[r.horizon] || r.horizon}`),
    h("div", { class: "er-live" },
      h("div", {},
        h("div", { class: "eyebrow" }, "실전 승률"),
        h("strong", { class: tone }, erRate(lv.win)),
        h("p", {}, lv.n > 0 ? `종료 ${lv.n}건 · 전체 평균 ${erRate(lv.base_win)}` : "아직 종료된 사례 없음")),
      h("div", {},
        h("div", { class: "eyebrow" }, "SPY 대비 중간값"),
        h("strong", { class: cls(lv.median) }, erPct(lv.median)),
        h("p", {}, `평균 ${erPct(lv.mean)}`)),
      h("div", {},
        h("div", { class: "eyebrow" }, "진행 중"),
        h("strong", {}, `${r.open.length}건`),
        h("p", {}, "기간 끝나면 자동 채점"))),
    h("p", { class: `er-verdict st-${lv.state}` }, verdict),
    h("details", { class: "er-research-toggle" },
      h("summary", {}, `2026 과거 연구 성적 보기 (승률 ${erRate(x.win)} · ${x.n}건 · 중간값 ${erPct(x.median)})`),
      h("p", {},
        `2026 기준 승률 ${erRate(x.base)} 대비 ${erRate(x.win)} · 분기별 1~3월 ${erRate(q1[0])} / 4~6월 ${erRate(q2[0])} / 7~9월 ${erRate(q3[0])} · `,
        `대형주만 ${erRate(x.big[0])}(${x.big[1]}건) · 2025년 참고 ${erRate(x.y2025[0])}(전체 평균 ${erRate(x.y2025[1])})`)));
}

function erFeat(row) {
  const bits = [];
  if (row.mcap_b != null) bits.push(`시총 ${row.mcap_b >= 100 ? Math.round(row.mcap_b) : row.mcap_b.toFixed(1)}B`);
  if (row.vol_ratio != null) bits.push(`거래량 ${row.vol_ratio.toFixed(1)}배`);
  if (row.eps != null) bits.push(`EPS ${erPct(row.eps, 0)}`);
  if (row.gap != null) bits.push(`시초가 ${erPct(row.gap)}·장중 ${erPct(row.o2c)}`);
  if (row.d5_x != null) bits.push(`5일 흐름 ${erPct(row.d5_x)}`);
  if (row.pre60_x != null) bits.push(`발표 전 60일 ${erPct(row.pre60_x, 0)}`);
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

function erCore(data) {
  const c = data.core, rules = Object.fromEntries(data.rules.map((r) => [r.code, r]));
  const rows = c.entries;
  const up = data.upcoming;

  return h("section", { class: "card er-core" },
    h("header", {},
      h("h2", {}, `핵심 규칙 (${c.buy.join("·")}) 진입 예정 종목`),
      h("span", { class: "sub" }, "실적 후 매매로 쓰기로 정한 핵심 규칙이에요 · 미국 정규장 시작가 기준(한국시간 23:30 / 서머타임 22:30)")),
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
      : h("p", { class: "er-empty" }, "지금은 핵심 규칙(K1·K2)에 걸려 진입을 기다리는 종목이 없어요."),
    h("div", { class: "er-avoid-box" },
      h("div", { class: "er-avoid-head" },
        h("b", {}, `추격 매수 주의 종목 (${c.avoid.join("·")} ${rules[c.avoid[0]].label})`),
        !c.avoid_now.length && h("span", { class: "er-dim" }, "지금은 해당 종목이 없어요")),
      c.avoid_now.length
        ? h("div", { class: "er-avoid-tags" }, c.avoid_now.map((r) =>
            h("span", { class: "er-tag avoid", title: `실적 반영일 ${md(r.reaction)} · ${erFeat(r)}` }, r.ticker)))
        : null,
      h("small", {}, "실적날 오르고 5일 더 뛴 중형주예요. 과거 연구에선 그 뒤 한 달 동안 시장(SPY)을 이긴 비율이 26%뿐이었어요.")),
    h("details", { class: "mini-details" },
      h("summary", {}, `보조 규칙 포함 전체 진입 예정 보기 (${up.length}건)`),
      up.length
        ? erTable([["예정일"], ["규칙", "er-rc"], ["종목", "er-tk"], ["실적 반영일"], ["실적날 SPY 대비"], ["충족 조건", true]],
            up.map((row) => h("tr", { class: row.side === "buy" ? "er-hit" : "er-avoid" },
              h("td", {}, md(row.entry_date)),
              h("td", { class: "er-rc" }, h("span", { class: `er-tag ${row.side}` }, row.code), h("small", { class: "er-dim" }, ` ${row.label}`)),
              h("td", { class: "er-tk" }, erTicker(row)),
              h("td", {}, md(row.reaction)),
              h("td", { class: cls(row.r0_x) }, erPct(row.r0_x)),
              h("td", { class: "er-feat" }, erFeat(row)))))
        : h("p", { class: "er-dim", style: "margin:4px 0 0" }, "보조 규칙까지 포함해도 지금 진입을 기다리는 종목이 없어요.")),
    h("p", { class: "card-foot-note" },
      "승률 70% 안팎은 10번 중 3번은 시장에 진다는 뜻이에요. 후보를 거르는 참고 화면이며 수량이나 비중은 정하지 않아요."));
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
      allRows.push({ ...row, code: r.code, label: r.label, side: r.side, core: r.core });
    }
  }
  allRows.sort((a, b) => (b.entry_date || b.reaction || "").localeCompare(a.entry_date || a.reaction || ""));

  const countFor = (filter) => {
    if (filter === "core") return allRows.filter((r) => r.core).length;
    if (filter === "aux") return allRows.filter((r) => !r.core).length;
    return allRows.filter((r) => r.code === filter).length;
  };
  const openTotal = data.rules.reduce((s, r) => s + r.open.length, 0);
  const closedTotal = data.rules.reduce((s, r) => s + r.closed.length, 0);

  const visible = allRows.filter((r) => {
    if (ER.caseFilter === "core") return r.core;
    if (ER.caseFilter === "aux") return !r.core;
    return r.code === ER.caseFilter;
  });

  const filters = [
    ["core", "핵심 전체"],
    ...data.rules.filter((r) => r.core).map((r) => [r.code, r.code]),
    ["aux", "보조 전체"],
    ...data.rules.filter((r) => !r.core).map((r) => [r.code, r.code]),
  ];

  const isClosed = statusKey === "closed";
  return h("section", { class: "card" },
    h("div", { class: "er-filter-bar" },
      h("div", { class: "er-pills", role: "group", "aria-label": "규칙 필터" },
        filters.map(([key, label]) => {
          const n = countFor(key);
          return h("button", {
            type: "button", class: `er-pill${ER.caseFilter === key ? " on" : ""}`,
            onclick: () => { ER.caseFilter = key; erRenderCases(); },
          }, label, h("small", {}, String(n)));
        })),
      h("div", { class: "er-seg", role: "group", "aria-label": "진행 상태 선택" },
        h("button", { type: "button", class: !isClosed ? "on" : "", onclick: () => { ER.caseStatus = "open"; erRenderCases(); } },
          `진행 중 (${openTotal})`),
        h("button", { type: "button", class: isClosed ? "on" : "", onclick: () => { ER.caseStatus = "closed"; erRenderCases(); } },
          `종료됨 (${closedTotal})`))),
    visible.length
      ? erTable([
          ["규칙", "er-rc"], ["종목", "er-tk"], ["실적 반영일"], ["진입일"], ["실적날 SPY 대비"],
          ["충족 조건", true], [isClosed ? "최종 성적(SPY 대비)" : "현재 성적(SPY 대비)"], ["경과"], ["시각 출처"],
        ], visible.map((row) => h("tr", { class: row.side === "buy" ? "er-hit" : "er-avoid" },
          h("td", { class: "er-rc" }, h("span", { class: `er-tag ${row.side}` }, row.code), h("small", { class: "er-dim" }, ` ${row.label}`)),
          h("td", { class: "er-tk" }, erTicker(row)),
          h("td", {}, md(row.reaction)),
          h("td", {}, md(row.entry_date)),
          h("td", { class: cls(row.r0_x) }, erPct(row.r0_x)),
          h("td", { class: "er-feat" }, erFeat(row)),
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
  const coreRules = data.rules.filter((r) => r.core);
  const auxRules = data.rules.filter((r) => !r.core);
  const auxAlarms = auxRules.filter((r) => r.live.state === "alarm").length;
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));

  mount(root,
    h("section", { class: "page-heading" },
      h("div", { class: "heading-copy" },
        h("h1", {}, "실적 뒤 흐름"),
        h("p", {}, `실적 발표 뒤 자주 통했던 패턴을 자동으로 모아 채점하고, 지금 장세에서도 먹히는지 살펴요 (${md(data.live_start)}부터 실전 집계).`)),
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
      ["er-rules", "② 핵심 규칙 (K1·K2·X2)"],
      ["er-cases", "③ 규칙별 사례"],
      ["er-recent", "④ 최근 실적 발표"],
    ]),
    data.warning && h("div", { class: "banner", role: "status" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", {}, data.warning)),

    h("section", { class: "zone", id: "er-core", "aria-label": "1단계 오늘 진입과 주의 종목" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "01"),
        h("div", {}, h("h2", {}, "오늘 챙겨볼 종목"), h("p", {}, "핵심 규칙(K1·K2) 진입 예정 종목과 추격 매수를 피해야 할 종목(X2)이에요."))),
      erCore(data)),

    h("section", { class: "zone", id: "er-rules", "aria-label": "2단계 규칙별 실전 성적" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "02"),
        h("div", {}, h("h2", {}, "핵심 규칙 성적표 (K1 · K2 · X2)"),
          h("p", {}, `끝난 사례가 ${need}건 이상 쌓였을 때 승률이 50% 아래로 무너지면 경보를 띄우고 사용을 멈춰요.`))),
      h("div", { class: "er-rules" }, coreRules.map((r) => erCard(r, need))),
      h("details", { class: "card er-aux-panel" },
        h("summary", {},
          h("span", {}, `보조 규칙 ${auxRules.length}개 펼쳐 보기 (매수 참고 K3~K5 · 주의 참고 X1·X3)`),
          auxAlarms ? h("span", { class: "status-pill is-alert" }, `경보 ${auxAlarms}건`) : h("span", { class: "status-pill" }, "참고용")),
        h("div", { class: "er-rules is-aux" }, auxRules.map((r) => erCard(r, need))))),

    h("section", { class: "zone", id: "er-cases", "aria-label": "3단계 규칙별 사례" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "03"),
        h("div", {}, h("h2", {}, "규칙별 진행 중 · 종료 사례"),
          h("p", {}, "규칙 버튼과 진행 상태 버튼을 눌러 종목별 SPY 대비 성적을 한눈에 비교해 보세요."))),
      h("div", { id: "er-cases-host" }, erCases(data))),

    h("section", { class: "zone", id: "er-recent", "aria-label": "4단계 최근 실적 발표" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step is-lab" }, "04"),
        h("div", {}, h("h2", {}, "최근 10거래일 실적 발표"),
          h("p", {}, "시총 30억 달러 이상 미국 기업들의 최근 실적 반응과 규칙 충족 여부예요."))),
      h("div", { id: "er-recent-host" }, erRecent(data))),

    h("details", { class: "notes-panel" },
      h("summary", {}, "계산 방법과 경보 기준 자세히 보기"),
      h("ul", {},
        h("li", {}, data.method),
        h("li", {}, `경보 기준: 끝난 실전 사례가 ${need}건 이상일 때 매수 규칙은 승률 50% 미만, 주의 규칙은 승률 50% 초과면 경보가 떠요. 경보가 뜬 규칙은 바로 멈춰요.`),
        h("li", {}, "엄선 기준: 2026 전방 검증을 통과한 규칙 325개를 다음 날 시가 진입으로 다시 재서, 2026 승률이 전체 평균보다 ±15%p 이상이고 1~3월·4~6월·7~9월 세 시즌 모두 ±8%p 이상, 중간 초과수익 ±2% 이상, 대형주(시총 100억 달러 이상)에서도 같은 방향인 것만 추린 뒤(51개) 대표 8개를 골랐어요."),
        h("li", {}, "근거 연구: data/derived/analysis/earnings_trend/rules_report.md §7 · 운영 정본: docs/desk_system.md §15."),
        h("li", {}, "승률 60~70%는 10번 중 3~4번은 틀린다는 뜻이에요. 규칙은 후보를 거르는 참고 도구이며 매수 추천이 아니에요."))));
}

window.addEventListener("desk:tab", (e) => {
  if (e.detail === "erules") erLoad();
});
