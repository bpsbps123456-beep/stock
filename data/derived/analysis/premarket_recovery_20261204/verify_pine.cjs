// Run with PineTS 0.13.1 and fixtures produced by backtest.py pine-fixtures.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { Indicator, PineTS } = require("pinets");

const source = fs.readFileSync(path.join(__dirname, "recovery.pine"), "utf8");
new Indicator(source).prepare();
const args = process.argv.slice(2);
function readOption(name) {
    const index = args.indexOf(name);
    if (index < 0) return null;
    const [, file] = args.splice(index, 2);
    return JSON.parse(fs.readFileSync(file, "utf8"));
}
const weakness = readOption("--weakness");
const checkpoints = readOption("--checkpoints");
const onset = readOption("--onset");

// PineTS models its session namespace as a 24/7 market. Pass the two exchange
// flags through the otherwise unused volume field. Prices, times and rule code
// are identical to the chart source. Additional plots only expose its state.
const instrumented = source
    .replace("session.islastbar_regular", "(volume == 2)")
    .replace("session.ismarket", "(volume >= 1)") + [
        "",
        'plot((dipMark ? 1 : 0) + (confirmMark ? 2 : 0) + (regainMark ? 4 : 0), "audit_marks")',
        'plot(state, "audit_state")',
        'plot(pastWins, "audit_wins")',
        'plot(pastDips, "audit_dips")',
        weakness ? 'plot((weakMark ? 1 : 0) + (failToday ? 2 : 0) + (repairToday ? 4 : 0) + (failNext ? 8 : 0) + (repairNext ? 16 : 0), "audit_weakness")' : "",
        checkpoints ? 'plot((checkpointStrong ? 1 : 0) + (checkpointWeak ? 2 : 0), "audit_check")' : "",
        onset ? 'plot((onsetMark ? 1 : 0) + (repeatOnset ? 2 : 0), "audit_onset")' : "",
    ].join("\n");

async function verify(symbol, mode, setting) {
    const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, "cache", "pine_" + symbol + ".json")));
    const candles = fixture.bars.map(([openTime, open, high, low, close, flag]) => ({
        openTime, closeTime: openTime + 300000, open, high, low, close, volume: flag,
    }));
    const provider = {
        getMarketData: async () => candles,
        getSymbolInfo: async () => ({
            ticker: symbol, tickerid: symbol, timezone: "America/New_York", type: "fund",
            currency: "USD", minmove: 1, pricescale: 100, mintick: 0.01, session: "extended",
        }),
    };
    const engine = new PineTS(provider, symbol, "5", candles.length);
    const inputs = { "하락을 찾는 시간대": mode === "full" ? "24시간" : "프리장만" };
    if (onset) inputs["회복장 초입 관찰 (QQQ 프리장)"] = true;
    if (setting) {
        const [minutes, portion] = setting.split("-");
        inputs["연구용 회복 확인"] = minutes + "분 · " + portion + "%";
    }
    const indicator = new Indicator(instrumented, inputs);
    const { plots } = await engine.run(indicator);
    const target = fixture.expected[mode];
    const marks = Object.fromEntries(plots.audit_marks.data.filter(p => p.value > 0).map(p => [p.time, p.value]));
    const states = {};
    for (const [index, point] of plots.audit_state.data.entries()) {
        if (Object.hasOwn(target.states, point.time)) {
            states[point.time] = [point.value, plots.audit_wins.data[index].value, plots.audit_dips.data[index].value];
        }
    }
    assert.deepEqual(marks, target.events, symbol + " " + mode + " event marks");
    assert.deepEqual(states, target.states, symbol + " " + mode + " prior-session regime");
    const signals = Object.values(marks).reduce((n, bits) => n + [1, 2, 4].filter(bit => bits & bit).length, 0);
    console.log(symbol, mode, "matched", signals, "signals and", Object.keys(states).length, "opening states");
    if (onset) {
        const expected = symbol === "QQQ" && mode === "pre" ? Object.fromEntries(
            Object.entries(onset).filter(([time]) => Number(time) <= candles.at(-1).openTime)) : {};
        const actual = Object.fromEntries(plots.audit_onset.data.filter(p => p.value > 0).map(p => [p.time, p.value]));
        assert.deepEqual(actual, expected, symbol + " " + mode + " onset and repeat marks");
        console.log(symbol, mode, "matched", Object.keys(actual).length, "onset days of which",
            Object.values(actual).filter(bits => bits & 2).length, "repeat days");
    }
    if (weakness) {
        const losses = Object.fromEntries(plots.audit_weakness.data.filter(p => p.value > 0).map(p => [p.time, p.value]));
        assert.deepEqual(losses, weakness[symbol][mode], symbol + " " + mode + " weakness/first/second-close marks");
        const count = Object.values(losses).reduce((n, bits) => n + [1, 2, 4, 8, 16].filter(bit => bits & bit).length, 0);
        console.log(symbol, mode, "matched", count, "weakness and close marks");
    }
    if (checkpoints) {
        const actual = Object.fromEntries(plots.audit_check.data.filter(p => p.value > 0).map(p => [p.time, p.value]));
        const expected = setting ? checkpoints[symbol][mode][setting] : {};
        assert.deepEqual(actual, expected, [symbol, mode, setting, "checkpoint marks"].join(" "));
        console.log(symbol, mode, setting || "off", "matched", Object.keys(actual).length, "checkpoint marks");
    }
}

async function main() {
    for (const symbol of args.length ? args : ["SPY", "QQQ", "SOXX"]) {
        for (const mode of ["full", "pre"]) {
            await verify(symbol, mode);
            for (const setting of Object.keys(checkpoints?.[symbol]?.[mode] || {})) await verify(symbol, mode, setting);
        }
    }
}

main().catch(error => { console.error(error.message.slice(0, 2200)); process.exitCode = 1; });
