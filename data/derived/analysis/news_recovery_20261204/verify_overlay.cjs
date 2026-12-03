// Replay the Pine source with a five-minute clock and no network market-data provider.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { Indicator, PineTS } = require("pinets");

const source = fs.readFileSync(path.join(__dirname, "news_overlay.pine"), "utf8");
new Indicator(source).prepare();
const readCsv = [
    "import csv,json,sys",
    "with open(sys.argv[1],encoding='utf8') as f: print(json.dumps(list(csv.DictReader(f))))",
].join("\n");
function read(name) {
    const python = process.platform === "win32" ? "py" : "python3";
    return JSON.parse(execFileSync(python, ["-c", readCsv, path.join(__dirname, name)], { encoding: "utf8" }));
}
const events = read("events.csv");
const daily = read("daily.csv");
const signals = read("signals.csv");
const start = Date.parse("2026-06-03T04:00:00Z");
const cutoff = Date.parse("2026-12-03T17:35:00Z");
const step = 300000;
const windowMs = 48 * 3600000;
const isoMs = value => Date.parse(value.replace(" ", "T"));
const checks = new Map();
for (const row of [...daily, ...signals]) {
    const at = isoMs(row.asof || row.at);
    if (at >= start && at <= cutoff) checks.set(at, [+row.positive, +row.negative]);
}
// Check both edges of the 48-hour interval and the first completed bar after a publication.
for (const event of events) {
    for (const offset of [0, windowMs]) {
        const edge = Math.ceil((isoMs(event.available_at) + offset) / step) * step;
        for (const at of [edge - step, edge, edge + step]) {
            if (at < start || at > cutoff) continue;
            const active = events.filter(e => isoMs(e.available_at) <= at && isoMs(e.available_at) > at - windowMs);
            checks.set(at, [1, -1].map(sign => new Set(active.filter(e => +e.direction === sign).map(e => e.origin)).size));
        }
    }
}
async function verify() {
    const times = [...checks.keys()].sort((a, b) => a - b);
    const candles = times.map(closeTime => ({ openTime: closeTime - step, closeTime,
        open: 100, high: 101, low: 99, close: 100, volume: 1 }));
    const provider = { getMarketData: async () => candles, getSymbolInfo: async () => ({
        ticker: "SOXX", tickerid: "SOXX", type: "fund", timezone: "America/New_York",
        currency: "USD", minmove: 1, pricescale: 100, mintick: 0.01, session: "extended",
    }) };
    const engine = new PineTS(provider, "SOXX", "5", candles.length);
    const { plots } = await engine.run(new Indicator(source));
    for (const [i, at] of times.entries()) {
        const [up, down] = checks.get(at);
        assert.deepEqual([plots["48h 긍정 기관"].data[i].value, plots["48h 부정 기관"].data[i].value],
            [up, down], new Date(at).toISOString());
        assert.equal(plots["뉴스 방향"].data[i].value, up >= 2 && up > down ? 1 : down >= 2 && down > up ? -1 : 0);
    }
    console.log("Matched institution counts and states at", times.length, "five-minute closes");
    const a = Date.parse("2026-08-18T14:32:00Z");
    const b = a + 240000;
    const manualTimes = [a - 120000, a + 180000, a + 480000, a + windowMs + 180000, b + windowMs + 240000];
    const manualCandles = manualTimes.map(closeTime => ({
        openTime: closeTime - step, closeTime, open: 100, high: 101, low: 99, close: 100, volume: 1,
    }));
    for (const [second, expected] of [["B", [0, 0, 1, 0, 0]], [" a ", [0, 0, 0, 0, 0]]]) {
        const manual = new Indicator(source, { "기사 1 방향": "긍정", "기사 2 방향": "긍정",
            "기사 1 원기관": "A", "기사 2 원기관": second, "기사 1 공개 시각": a, "기사 2 공개 시각": b });
        const extra = new PineTS({ ...provider, getMarketData: async () => manualCandles }, "SOXX", "5", manualCandles.length);
        const run = await extra.run(manual);
        assert.deepEqual(run.plots["뉴스 방향"].data.map(p => p.value), expected);
    }
    console.log("Matched two manual articles, normalized duplicate and 48-hour expiry");
}
verify().catch(error => { console.error(error.message.slice(0, 1200)); process.exitCode = 1; });
