"use strict";
/* 실적 뒤 흐름(§15) — renders /api/erules.
   운영하는 규칙은 추격 금지 X1·X3뿐이고, K1은 매수에 쓰지 않고 기록·채점만 한다(2026-12-16).
   1) 추격 매수 금지 (X1·X3): 종목 빠른 검색 + 접이식 목록
   2) 실전 성적표: X1·X3 경보·유지 상태 점검 + 기록만 하는 K1
   3) 하단 접이식 원장: K1 기록·종료 사례·전체 진행 사례·최근 10일 발표 (데이터·자동 채점 보존) */

const ER = {
  data: null,
  request: 0,
  avoidQuery: "",
  onlyMatched: true,
  onlyAI: false,
  caseFilter: "K1",
  caseStatus: "closed",
};
const ER_STATE = { building: ["기록 중", ""], holding: ["유지 중", "up"], alarm: ["경보 · 중단", "down"] };
const ER_RECORD_VERDICT = { alarm: "지금 성적은 기준 미달", holding: "지금 성적은 기준 통과", building: "종료 사례를 모으는 중" };
const ER_SRC = { sec: "SEC", nasdaq: "나스닥", yf: "야후" };

const ER_COND_CHIP = {
  "실적날 거래량이 직전 50거래일 평균의 3배 이상": "거래량 3배↑",
  "나스닥 업종 Industrials": "산업재",
  "나스닥 업종 Finance": "금융주",
  "EPS 서프라이즈 +3~15%": "EPS +3~15%",
  "반응 뒤 5거래일 SPY 대비 −3% 이하": "5일 SPY대비 −3%↓",
  "반응 뒤 5거래일 SPY 대비 +3% 이상": "5일 SPY대비 +3%↑",
  "실적날 상승이 평소 하루 변동의 3배 이상": "변동 3배↑ 급등",
  "+3% 이상 갭 상승 뒤 장중 +1% 더 오름": "갭+3% · 장중+1%",
};
const ER_HORIZON_SHORT = {
  "반응일 +25거래일 종가까지(약 19거래일 보유)": "19거래일 보유",
  "다음 실적 반응일 전날 종가까지": "다음 실적 전까지",
  "반응일 +25거래일 종가까지": "19거래일 보유",
};
const ER_AVOID_WHY = {
  X1: "실적날 급등한 산업재 · 실전 66% 손실 (평균 −3.7%)",
  X3: "실적 뒤 5일 추가 상승한 금융주 · 실전 78% 손실 (평균 −4.4%)",
};

const erPct = (v, d = 1) => (v == null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}%`);
const erRate = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const erTime = (s) => (s ? new Date(s).toLocaleString("ko-KR", { timeZone: "Asia/Seoul", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }) : "—");

/* 운영 목록(추격 금지)에 없는 규칙 = 기록만. 다시 켜기 전의 옛 서버 자료에서도 K1이 매수로 보이지 않게 core.avoid로 가린다. */
const erRecordOnly = (code) => !ER.data.core.avoid.includes(code);
const erTag = (code) => h("span", { class: `er-tag${erRecordOnly(code) ? "" : " avoid"}` }, code);

async function erLoad(refresh = false) {
  const seq = ++ER.request;
  const btn = $("#er-refresh");
  if (btn) { btn.disabled = true; btn.textContent = refresh ? "받는 중…" : "불러오는 중…"; }
  try {
    const data = await api("/api/erules" + (refresh ? "?refresh=1" : ""));
    if (seq !== ER.request) return;
    ER.data = data;
    erRender();
    if (refresh) toast("실적 달력과 주가를 새로 채점했어요");
  } catch (error) {
    if (seq !== ER.request) return;
    const box = h("div", { class: "er-error", role: "alert" },
      "실적 자료 불러오기 실패: " + error.message,
      h("button", { class: "btn", type: "button", onclick: () => erLoad() }, "다시 시도"));
    if (ER.data) { erRender(); $("#erules-view").prepend(box); }
    else mount($("#erules-view"), box);
  }
}

function erChip(state, n, need) {
  const [label, tone] = ER_STATE[state] || [state, ""];
  return h("span", { class: `er-chip ${tone} s-${state}` }, state === "building" ? `${label} ${n}/${need}` : label);
}

function erFeat(row) {
  const bits = [];
  if (row.mcap_b != null) bits.push(`${row.mcap_b >= 100 ? Math.round(row.mcap_b) : row.mcap_b.toFixed(1)}B`);
  if (row.vol_ratio != null) bits.push(`거래량 ${row.vol_ratio.toFixed(1)}배`);
  if (row.eps != null) bits.push(`EPS ${erPct(row.eps, 0)}`);
  if (row.gap != null) bits.push(`갭 ${erPct(row.gap)}·장중 ${erPct(row.o2c)}`);
  if (row.d5_x != null) bits.push(`5일 ${erPct(row.d5_x)}`);
  return bits.join(" · ");
}

function erTicker(row) {
  return [
    h("b", { class: "mono" }, row.ticker),
    row.ai && h("span", { class: "tag", title: "AI 관련주" }, row.ai),
    h("small", {}, row.name),
  ];
}

function erTable(head, rows, tall = false) {
  return h("div", { class: `er-scroll${tall ? " tall" : ""}` }, h("table", { class: "er-table" },
    h("thead", {}, h("tr", {}, head.map(([t, c]) => h("th", { class: c === true ? "er-feat" : c || null }, t)))),
    h("tbody", {}, rows)));
}

/* ----------------------------------------------------- 1. X1·X3 추격 금지 */
function erRenderAvoidResult() {
  const host = $("#er-avoid-result");
  const clearBtn = $("#er-avoid-clear");
  if (!host || !ER.data) return;
  const allAvoid = ER.data.core.avoid_now || [];
  const q = ER.avoidQuery.trim().toUpperCase();
  if (clearBtn) clearBtn.hidden = !ER.avoidQuery;
  if (!q) { mount(host); return; }
  const hits = allAvoid.filter((r) => r.ticker.toUpperCase().includes(q) || (r.name || "").toUpperCase().includes(q));
  mount(host, hits.length
    ? h("div", { class: "er-check-result is-hit" },
        h("b", {}, `⚠ 매수 금지 해당 (${hits.length}건)`),
        h("div", { class: "er-avoid-tags" }, hits.slice(0, 16).map((r) =>
          h("span", { class: "er-tag avoid", title: `반영 ${md(r.reaction)} · 실제 ${erPct(r.raw)}` },
            `${r.ticker} (${r.code} · ${erPct(r.raw)})`))))
    : h("div", { class: "er-check-result is-clear" }, `✓ ‘${q}’ 는 현재 X1·X3 추격 매수 금지 목록에 없어요.`));
}

function erAvoidBoard(data) {
  const rules = Object.fromEntries(data.rules.map((r) => [r.code, r]));
  const allAvoid = data.core.avoid_now || [];

  const groupRow = (code) => {
    const rule = rules[code];
    if (!rule) return null;
    const list = allAvoid.filter((r) => r.code === code);
    const badge = (r) => h("span", {
      class: "er-tag avoid",
      title: `실적 ${md(r.reaction)} · 진입 ${md(r.entry_date)} · 실제 ${erPct(r.raw)}`,
    }, r.ticker);
    return h("details", { class: "er-avoid-acc" },
      h("summary", {},
        h("span", { class: "er-tag avoid" }, code),
        h("b", {}, rule.label),
        h("span", { class: "status-pill is-subtle" }, `${list.length}종목`),
        h("span", { class: "er-dim" }, ER_AVOID_WHY[code] || "")),
      list.length
        ? h("div", { class: "er-avoid-tags", style: "margin-top:10px" }, list.map(badge))
        : h("p", { class: "er-empty-sm" }, "해당 종목 없음"));
  };

  const input = h("input", {
    type: "search",
    class: "er-search",
    value: ER.avoidQuery,
    placeholder: "종목 코드로 금지 여부 확인 (예: FUTU, LI, GWW)",
    "aria-label": "추격 매수 금지 종목 검색",
    oninput: (e) => {
      ER.avoidQuery = e.target.value;
      erRenderAvoidResult();
    },
  });
  const clearBtn = h("button", {
    id: "er-avoid-clear",
    type: "button",
    class: "btn ghost",
    hidden: !ER.avoidQuery,
    onclick: () => { ER.avoidQuery = ""; input.value = ""; erRenderAvoidResult(); input.focus(); },
  }, "지우기");

  const card = h("section", { class: "card er-avoid-card" },
    h("header", {},
      h("div", { class: "title-group" },
        h("h2", {}, "추격 매수 금지 (X1 · X3)"),
        h("span", { class: "status-pill is-alert" }, `현재 ${allAvoid.length}종목`)),
      h("span", { class: "sub" }, "관심 종목을 사기 전에 금지 목록에 걸렸는지 검색해 보세요")),
    h("div", { class: "er-search-row" }, input, clearBtn),
    h("div", { id: "er-avoid-result" }),
    h("div", { class: "er-avoid-list" }, (data.core.avoid || []).map(groupRow)));
  requestAnimationFrame(erRenderAvoidResult);
  return card;
}

/* ----------------------------------------------------- 2. 규칙 성적표 카드 */
function erCard(r, need) {
  const lv = r.live;
  const buy = r.side === "buy", record = erRecordOnly(r.code);
  const hasRaw = lv.all_raw_mean != null;
  const rawMean = lv.all_raw_mean;
  const rawMedian = lv.all_raw_median;
  const rawWin = lv.all_raw_win;
  const lossRate = rawWin == null ? null : 1 - rawWin;

  const verdict = record
    ? `매수에 쓰지 않아요 · ${ER_RECORD_VERDICT[lv.state]}`
    : lv.state === "alarm"
      ? "손실 방어 약화 → 경보 중단"
      : lv.state === "holding"
        ? "높은 손실 비율 · 추격 방지 유효"
        : `종료 ${need}건 모이면 경보 판정`;

  const meanTone = rawMean == null ? "" : cls(rawMean);
  const rateTone = rawWin == null ? "" : (buy ? cls(rawWin - 0.5) : cls(0.5 - rawWin));
  const x = r.research, [q1, q2, q3] = x.seasons;

  const ratioBar = rawWin != null
    ? h("div", { class: "er-ratio-bar", title: `수익 ${erRate(rawWin)} · 손실 ${erRate(lossRate)}` },
        h("div", { class: "er-ratio-win", style: `width:${Math.round(rawWin * 100)}%` }),
        h("div", { class: "er-ratio-loss", style: `width:${Math.round(lossRate * 100)}%` }))
    : null;

  return h("section", { class: `card er-rule${record ? "" : ` st-${lv.state} is-core`}` },
    h("header", {},
      h("span", { class: "er-code" }, r.code),
      h("h3", {}, r.label),
      h("span", { class: `er-side${record ? "" : " avoid"}` }, record ? "기록만" : "매수 금지"),
      record ? null : erChip(lv.state, lv.n, need)),
    h("div", { class: "er-cond-chips" },
      r.conditions.map((c) => h("span", { class: "tag" }, ER_COND_CHIP[c] || c)),
      h("span", { class: "tag" }, ER_HORIZON_SHORT[r.horizon] || r.horizon)),
    h("div", { class: "er-live" },
      h("div", {},
        h("div", { class: "eyebrow" }, "실제 수익 평균"),
        h("strong", { class: meanTone }, hasRaw ? erPct(rawMean) : "—"),
        h("p", {}, hasRaw ? `중앙 ${erPct(rawMedian)}` : "갱신 필요")),
      h("div", {},
        h("div", { class: "eyebrow" }, buy ? "수익 비율" : "손실 비율"),
        h("strong", { class: rateTone }, buy ? erRate(rawWin) : erRate(lossRate)),
        h("p", {}, `${lv.all_n ?? 0}건 (종료 ${lv.n})`)),
      h("div", {},
        h("div", { class: "eyebrow" }, "동료 대비"),
        h("strong", { class: cls(lv.peer_median) }, erPct(lv.peer_median)),
        h("p", {}, `동료 ${erRate(lv.peer_win)}`))),
    ratioBar,
    h("p", { class: `er-verdict${record ? "" : ` st-${lv.state}`}` }, verdict),
    h("details", { class: "er-research-toggle" },
      h("summary", {}, `2026 연구 (${erRate(x.win)} · ${x.n}건)`),
      h("p", {},
        `기준 ${erRate(x.base)} · 분기 ${erRate(q1[0])}/${erRate(q2[0])}/${erRate(q3[0])} · `,
        `대형주 ${erRate(x.big[0])}(${x.big[1]}건) · 2025 ${erRate(x.y2025[0])}`)));
}

/* ----------------------------------------------------- 3. 접이식 원장 기록 */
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
      allRows.push({ ...row, code: r.code });
    }
  }
  allRows.sort((a, b) => (b.entry_date || b.reaction || "").localeCompare(a.entry_date || a.reaction || ""));

  const countFor = (filter) => (filter === "all" ? allRows.length : allRows.filter((r) => r.code === filter).length);
  const openTotal = data.rules.reduce((s, r) => s + r.open.length, 0);
  const closedTotal = data.rules.reduce((s, r) => s + r.closed.length, 0);
  const visible = ER.caseFilter === "all" ? allRows : allRows.filter((r) => r.code === ER.caseFilter);

  const filters = [...data.rules.map((r) => [r.code, `${r.code} ${erRecordOnly(r.code) ? "기록" : "금지"}`]), ["all", "전체"]];
  const isClosed = statusKey === "closed";

  return h("div", { class: "er-archive-part" },
    h("div", { class: "er-filter-bar" },
      h("div", { class: "er-pills", role: "group", "aria-label": "규칙 필터" },
        filters.map(([key, label]) => h("button", {
          type: "button", class: `er-pill${ER.caseFilter === key ? " on" : ""}`,
          onclick: () => { ER.caseFilter = key; erRenderCases(); },
        }, label, h("small", {}, String(countFor(key)))))),
      h("div", { class: "er-seg", role: "group", "aria-label": "진행 상태" },
        h("button", { type: "button", class: isClosed ? "on" : "", onclick: () => { ER.caseStatus = "closed"; erRenderCases(); } },
          `종료 확정 (${closedTotal})`),
        h("button", { type: "button", class: !isClosed ? "on" : "", onclick: () => { ER.caseStatus = "open"; erRenderCases(); } },
          `전체 진행 중 (${openTotal})`))),
    visible.length
      ? erTable([
          ["규칙", "er-rc"], ["종목", "er-tk"], ["반영일"], ["진입일"], ["조건", true],
          [isClosed ? "실제 수익(확정)" : "실제 수익"], ["SPY 대비"], ["경과"], ["출처"],
        ], visible.map((row) => h("tr", { class: erRecordOnly(row.code) ? "" : "er-avoid" },
          h("td", { class: "er-rc" }, erTag(row.code)),
          h("td", { class: "er-tk" }, erTicker(row)),
          h("td", {}, md(row.reaction)),
          h("td", {}, md(row.entry_date)),
          h("td", { class: "er-feat" }, erFeat(row)),
          h("td", { class: cls(row.raw) }, h("b", {}, erPct(row.raw))),
          h("td", { class: cls(row.x) }, erPct(row.x)),
          h("td", {}, `${row.days ?? 0}일`),
          h("td", { class: "er-dim" }, ER_SRC[row.timing] || row.timing))), true)
      : h("p", { class: "er-empty-sm" }, isClosed ? "종료된 사례가 아직 없어요." : "진행 중인 사례가 없어요."));
}

function erRecent(data) {
  let rows = data.recent;
  if (ER.onlyMatched) rows = rows.filter((r) => r.hits.length || r.waits.length);
  if (ER.onlyAI) rows = rows.filter((r) => r.ai);
  const seg = (label, on, set) => h("button", {
    type: "button", role: "switch", "aria-checked": String(on),
    class: `er-toggle ${on ? "on" : ""}`, onclick: set,
  }, label);

  return h("div", { class: "er-archive-part" },
    h("div", { class: "er-filter-bar" },
      h("b", { style: "font-size:13.5px" }, `최근 10일 실적 발표 (${rows.length}/${data.recent.length}건)`),
      h("div", { class: "er-pills" },
        seg("규칙 일치만", ER.onlyMatched, () => { ER.onlyMatched = !ER.onlyMatched; erRenderRecent(); }),
        seg("AI 관련주만", ER.onlyAI, () => { ER.onlyAI = !ER.onlyAI; erRenderRecent(); }))),
    rows.length
      ? erTable([["종목", "er-tk"], ["반영일"], ["실적날 SPY대비"], ["규칙", "er-rc"], ["수치", true]],
          rows.map((row) => h("tr", {},
            h("td", { class: "er-tk" }, erTicker(row)),
            h("td", {}, md(row.reaction)),
            h("td", { class: cls(row.r0_x) }, erPct(row.r0_x)),
            h("td", { class: "er-rc" },
              row.hits.map(erTag),
              row.waits.map((c) => h("span", { class: "er-tag wait" }, `${c} 대기`))),
            h("td", { class: "er-feat" }, erFeat(row)))), true)
      : h("p", { class: "er-empty-sm" }, "조건에 맞는 최근 발표가 없어요."));
}

/* ------------------------------------------------------------------ render */
function erRender() {
  const data = ER.data, root = $("#erules-view");
  if (!data) return;
  const need = data.alarm_min_n;
  const closedTotal = data.rules.reduce((s, r) => s + r.closed.length, 0);
  const chip = (label, value) => h("span", { class: "chip" }, label, " ", h("b", null, value));
  const cards = [...data.rules].sort((a, b) => erRecordOnly(a.code) - erRecordOnly(b.code)); // 운영 규칙 먼저, 기록만은 뒤

  mount(root,
    h("section", { class: "page-heading" },
      h("div", { class: "page-heading-art" },
        h("div", { class: "heading-thumb" }, h("img", { src: "/static/img/earnings-pulse.svg", alt: "실적 뒤 흐름 차트 일러스트" })),
        h("div", {},
          h("h1", {}, "실적 뒤 흐름"),
          h("p", {}, `추격 금지 X1·X3 확인 · K1은 매수에 쓰지 않고 기록만 (${md(data.live_start)}~ 자동 채점)`))),
      h("div", { class: "page-meta" },
        h("div", { class: "chips", "aria-label": "갱신 상태" },
          chip("종가", md(data.latest_close)),
          chip("갱신", erTime(data.updated_at))),
        h("button", { class: "btn", id: "er-refresh", type: "button", onclick: () => erLoad(true) }, "↻ 새로 받기"))),

    data.warning && h("div", { class: "banner", role: "status" },
      h("span", { class: "ico", "aria-hidden": "true" }, "!"), h("span", {}, data.warning)),

    h("div", { id: "er-avoid-host" }, erAvoidBoard(data)),

    h("section", { class: "zone", id: "er-rules" },
      h("div", { class: "zone-head" },
        h("span", { class: "zone-step" }, "성적"),
        h("div", {}, h("h2", {}, "실전 성적표 (X1·X3 점검 · K1 기록)"))),
      h("div", { class: "er-rules" }, cards.map((r) => erCard(r, need)))),

    h("details", { class: "card er-archive" },
      h("summary", {},
        "K1 기록 · 과거 종료 · 전체 실적 원장 보기",
        h("span", { class: "status-pill is-subtle" }, `종료 ${closedTotal}건 · 최근 발표 ${data.recent.length}건`)),
      h("div", { id: "er-cases-host", style: "margin-top:14px" }, erCases(data)),
      h("div", { id: "er-recent-host", style: "margin-top:18px" }, erRecent(data))),

    h("details", { class: "notes-panel" },
      h("summary", {}, "계산 방법 · 경보 · 삭제 기준 자세히 보기"),
      h("ul", {},
        h("li", {}, data.method),
        h("li", {}, `경보 기준: 종료 ${need}건 이상일 때 추격 금지(X1·X3)는 실제 수익 평균 > 0% 이면서 수익 비율 > 50%면 중단해요. 기록만 하는 K1은 실제 수익 평균 ≤ 0% 또는 수익 비율 < 50%면 ‘기준 미달’로 표시해요.`),
        h("li", {}, "2026-12-16 정리: K1은 10월부터 종료 22건 중 36%만 플러스였고 같은 날 발표한 종목보다도 뒤처져 매수 목록에서 뺐어요. 기록은 계속 쌓고 2027년 1~2월 실적 시즌 뒤에 다시 봐요."),
        h("li", {}, "2026-12-08 정리: 실전 계좌 수익 점검에서 K2·K3·K4·K5·X2를 삭제하고 K1·X1·X3만 남겼어요."),
        h("li", {}, "참고 도구이며 매수 수량이나 비중은 정하지 않아요."))));
}

window.addEventListener("desk:tab", (e) => {
  if (e.detail === "erules") erLoad();
});
