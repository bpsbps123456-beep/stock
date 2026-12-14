// PineTS 0.13.1. Called by verify_indicator.py, using only local OHLCV.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {Indicator, PineTS} = require("pinets");
const source = fs.readFileSync(path.join(__dirname, "escape_reentry.pine"), "utf8").replaceAll("\r", "");
const read = rows => rows.map(([openTime, closeTime, open, high, low, close, volume]) =>
    ({openTime, closeTime, open, high, low, close, volume}));
const probes = {
    start: "phase", end: "latest", mark: "newMark ? phase : 0", alert: "flip ? latest : 0",
    why: "whyNow", ratio: "ratioNow", signal: "signalDay", first: "newMark ? dayOpen : na",
    red: "wLine", yellow: "rLine", warning: "warnNow ? 1 : 0", warnLine: "warnLvl",
};
// Only append read-only plots. Do not substitute reference calculations or modify Pine code.
const instrumented = source + "\n" + Object.entries(probes).map(([k, v]) =>
    'plot(' + v + ', "qa_' + k + '")').join("\n");

async function replay({sym, frame, daily, small = [], chart, inverse = false, settings = {}}) {
    const bars = read(daily);
    const five = read(small);
    const main = frame === "D" ? bars : frame === "5" ? five : read(chart);
    const provider = {
        async getMarketData(symbol, tf) {
            if (tf === frame) return main;
            if (tf === "D" || tf === "1D") return bars;
            if (tf === "5") return five;
            throw new Error("Unexpected timeframe " + tf);
        },
        async getSymbolInfo(symbol) {
            return {
                ticker: symbol, tickerid: symbol, timezone: "America/New_York", type: "fund",
                currency: "USD", minmove: 1, pricescale: 100, mintick: 0.01, session: "regular",
            };
        },
    };
    const eng = new PineTS(provider, inverse ? "SOXS" : sym, frame, main.length);
    const {plots} = await eng.run(new Indicator(instrumented, settings));
    const results = {};
    for (const key of Object.keys(probes)) {
        const series = plots["qa_" + key].data;
        if (series.length !== main.length || series.some((r, i) => r.time !== main[i].openTime))
            throw new Error("Time index mismatch " + sym + "/" + frame + "/" + key);
        results[key] = series.map(r => r.value);
    }
    results.tags = plots.__labels__.data.at(-1).value.map(({x, text, tooltip}) => [x, text, tooltip]);
    return results;
}

async function run() {
    const records = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const out = {};
    for (const [id, record] of Object.entries(records)) out[id] = await replay(record);
    fs.writeFileSync(process.argv[3], JSON.stringify(out));
}

run().catch(e => { console.error(String(e.stack).slice(0, 1200)); process.exitCode = 1; });
