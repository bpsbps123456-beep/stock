// PineTS 0.13.1. check_v3.py replays the frozen 12/14 edition.
// verify_rest.py passes the deployed source plus the 15m SOXS feed.
const fs = require("node:fs");
const path = require("node:path");
const { Indicator, PineTS } = require("pinets");
const [folder, code, month, deployment] = process.argv.slice(2);
const live = Boolean(deployment);
const read = name => JSON.parse(fs.readFileSync(path.join(folder, name + ".json"), "utf8"));
const source = fs.readFileSync(deployment || path.join(__dirname, "..", "soxs_rest_and_go_v3.pine"), "utf8");
const start = Date.UTC(2026, Number(month) - 1, 1);
const end = Date.UTC(2026, Number(month), 1);
function bars(sym) {
    return read(sym).filter(([t]) => t >= start - 86400000 && t < end)
        .map(([openTime, open, high, low, close, volume]) => ({
            openTime, closeTime: openTime + 60000, open, high, low, close, volume,
        }));
}
async function main() {
    const data = { SOXS: bars("SOXS"), SOXX: bars("SOXX") };
    const higher = live ? read("15m").filter(([t]) => t <= end && (code !== "cold" || t >= start - 86400000)).map(
        ([closeTime, open, high, low, close]) => ({
            openTime: closeTime - 900000, closeTime, open, high, low, close, volume: 1,
        })) : [];
    // PineTS 0.13.1 can return na at missing minutes even with gaps_off.
    // Forward-fill SOXX on the union of both clocks. Keep the true close
    // time in SOXX's unused volume so age checks still reject stale quotes.
    const merged = new Map(data.SOXX.map(b => [b.openTime, b]));
    for (const bar of data.SOXS) {
        if (!merged.has(bar.openTime)) merged.set(bar.openTime, null);
    }
    let prev;
    data.SOXX = [];
    for (const t of [...merged.keys()].sort((a, b) => a - b)) {
        prev = merged.get(t) ?? prev;
        if (prev) data.SOXX.push({...prev, openTime:t, closeTime:t + 60000, volume:prev.closeTime});
    }
    const startCode = source.indexOf("soxxBack(simple");
    const endCode = source.indexOf("sxTicker =");
    const adapted = source.slice(0, startCode)
        + source.slice(startCode, endCode).replaceAll("time_close", "volume")
            .replace("int right = age", "int right = age + 6")
        + source.slice(endCode);
    const provider = {
        getMarketData: async (symbol, tf) => String(tf) === "15" ? higher : data[symbol.split(":").pop()],
        getSymbolInfo: async symbol => ({
            ticker: symbol, tickerid: symbol, timezone: "America/New_York", type: "fund",
            currency: "USD", minmove: 1, pricescale: 100, mintick: .01, session: "extended",
        }),
    };
    const settings = {};
    if (+month !== 7) settings["집계 시작"] = start;
    if (code === "F8" || code === "F0") settings["손절 방식"] = code === "F8" ? "고정" : "끄기";
    if (code === "plain") settings["고변동 매수 시 손절폭 2배"] = false;
    const engine = new PineTS(provider, "SOXS", "1", data.SOXS.length);
    const { plots } = await engine.run(new Indicator(adapted + [
        "", 'plot(exitAt, "audit_exit")', 'plot(stepEvent ? 1 : 0, "audit_step")',
        'plot(stopHit ? 1 : targetHit ? 2 : 0, "audit_type")',
        ...(live ? ['plot(slotEnd, "audit_end")'] : []),
    ].join("\n"), settings));
    const series = key => plots[key].data;
    const value = (key, i) => series(key)[i].value;
    const actions = [], change = [], curve = [], stops = [];
    const ranks = [];
    let pos;
    for (const [i, {time, value: buy}] of series("매수 체결가").entries()) {
        if (time < start) continue;
        if (live) ranks.push([time, value("audit_end", i), value("시가 기준 동시간대 변동성 순위 %", i)]);
        if (Number.isFinite(buy)) {
            if (pos) throw new Error("overlap");
            pos = {start_kst: time, paid: buy};
            if (live) pos.target = value("매도 목표가", i);
        }
        if (value("audit_step", i)) change.push(time);
        const line = value("적용 손절선", i);
        if (Number.isFinite(line)) {
            const row = [time, line, value("손절가", i)];
            if (live) row.push(value("보유 손절 배수", i), value("목표가", i));
            stops.push(row);
        }
        const sold = value("매도 체결가", i);
        if (Number.isFinite(sold)) {
            if (!pos) throw new Error("unpaired exit");
            actions.push({...pos, end_kst: value("audit_exit", i), sold, reason: ["close","stop","target"][value("audit_type", i)]});
            pos = null;
        }
        const r = value("평가 포함 누적 %", i);
        if (r !== curve.at(-1)) curve.push(r);
    }
    const result = {actions, pos, change, curve, stops, mdd: series("1분 종가 평가 최대 낙폭 %").at(-1).value};
    if (live) result.ranks = ranks;
    fs.writeFileSync(path.join(folder, code + "-" + month + ".json"), JSON.stringify(result));
    if (live && ["F8", "F0", "cold"].includes(code)) {
        console.log(code, month, actions.length, "entries, changes", change.length);
        return;
    }
    const ref = read(code).filter(x=>x.start_kst>=start && x.start_kst<end);
    console.log(code, month, actions.length, "/", ref.length, "entry diff", actions.filter(x=>!ref.some(y=>x.start_kst===y.start_kst)).length, "changes",change.length,"open",!!pos);
}
main().catch(error => { console.error(error.stack.slice(0,1000)); process.exitCode=1; });
