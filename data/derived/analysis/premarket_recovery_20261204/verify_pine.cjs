// Run with PineTS 0.13.1 and fixtures produced by backtest.py pine-fixtures.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { Indicator, PineTS } = require("pinets");

const source = fs.readFileSync(path.join(__dirname, "recovery.pine"), "utf8");
new Indicator(source).prepare();
const args = process.argv.slice(2);
const weakFile = args[0] === "--weakness" ? args.splice(0, 2)[1] : null;
const weakness = weakFile ? JSON.parse(fs.readFileSync(weakFile, "utf8")) : null;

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
    ].join("\n");

async function verify(symbol, mode) {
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
    const indicator = new Indicator(instrumented, { "하락을 찾는 시간대": mode === "full" ? "24시간" : "프리장만" });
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
    if (weakness) {
        const losses = Object.fromEntries(plots.audit_weakness.data.filter(p => p.value > 0).map(p => [p.time, p.value]));
        assert.deepEqual(losses, weakness[symbol][mode], symbol + " " + mode + " weakness/first/second-close marks");
        const count = Object.values(losses).reduce((n, bits) => n + [1, 2, 4, 8, 16].filter(bit => bits & bit).length, 0);
        console.log(symbol, mode, "matched", count, "weakness and close marks");
    }
}

async function main() {
    for (const symbol of args.length ? args : ["SPY", "QQQ", "SOXX"]) {
        for (const mode of ["full", "pre"]) await verify(symbol, mode);
    }
}

main().catch(error => { console.error(error.message.slice(0, 2200)); process.exitCode = 1; });
