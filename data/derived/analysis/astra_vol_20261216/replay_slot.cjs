// Run via verify_slot.py with pinets@0.13.1. Volume carries the two research signal flags.
// Compare the actual Pine block to pandas ranks and an independent closed-bar trade loop.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { PineTS, Indicator } = require("pinets");
const source = fs.readFileSync(process.argv[2], "utf8").replaceAll("\r", "");
const rows = JSON.parse(fs.readFileSync(0, "utf8"));
const data = rows.map(([closeTime,open,high,low,close,signal]) =>
    ({openTime:closeTime-900000, closeTime, open, high, low, close, volume:signal+2}));
const start = source.indexOf("// ─── SOXS 동시간대 손절 시작");
const end = source.indexOf("string eventStr =", start);
assert(start > 0 && end > start);
const body = source.slice(start, end);
const prefix = `//@version=6
indicator("SOXS slot test")
string G_RSK = "Risk map"
int atrLen = 14
float stopAtr = 1.5
float t1R = 1.5
float t2R = 3.0
float atrV = ta.atr(atrLen)
bool longSig = volume == 3
bool shortSig = volume == 1
`;
const plots = ["atrV","slotKnown","slotBelow","slotWide ? 1 : 0","tSide","tEntry","tStop","tT1","tT2","openedLong ? 1 : 0","openedShort ? 1 : 0"];
const suffix = plots.map((v,i) => 'plot('+v+', "x'+i+'")').join("\n");
const provider = {
    getMarketData: async () => data,
    getSymbolInfo: async () => ({
        ticker:"SOXS",tickerid:"AMEX:SOXS",timezone:"America/New_York",type:"fund",
        currency:"USD",minmove:1,pricescale:100,mintick:.01,session:"extended"
    }),
};
async function run(enabled) {
    const script = prefix + (enabled ? body : body.replace("useSlotStop = input.bool(true,", "useSlotStop = input.bool(false,")) + suffix;
    const engine = new PineTS(provider,"SOXS","15",data.length);
    const {plots:actual} = await engine.run(new Indicator(script,{}));
    const counts = {enabled,bars:rows.length,ready:0,boundary:0,candidates:0,wideCandidates:0,buys:0,wideBuys:0,shorts:0,held:0};
    let side = 0, entry, stop, t1, t2;
    for (const [i,[time,,high,low,close,signal,atr,rank,trigger]] of rows.entries()) {
        const at = new Date(time).toISOString();
        const value = col => actual["x"+col].data[i].value;
        const check = (col,expected) => {
            const val = value(col);
            const ok = expected == null ? !Number.isFinite(val) : Math.abs(val - expected) < 1e-7;
            assert(ok,at+" "+plots[col]+" was "+val+" expected "+expected);
        };
        check(0,atr);
        const ready = enabled && rank != null;
        const wide = ready && rank >= 10;
        if (ready) {
            check(1,20);
            check(2,rank);
            counts.ready++;
            counts.boundary += rank === 10;
        } else {
            assert(value(1)<20,at+" premature slot");
        }
        check(3,+wide);
        if (trigger) {
            counts.candidates++;
            counts.wideCandidates += wide;
        }
        if (side === 1 && (low <= stop || high >= t2)) side = 0;
        if (side === -1 && (high >= stop || low <= t2)) side = 0;
        const open = signal && signal !== side;
        if (open) {
            assert(atr != null);
            side = signal;
            entry = close;
            stop = entry - side * (side === 1 && wide ? 3 : 1.5) * atr;
            t1 = entry + side * 2.25 * atr;
            t2 = entry + side * 4.5 * atr;
            counts.buys += side === 1;
            counts.wideBuys += side === 1 && wide;
            counts.shorts += side === -1;
        } else if (side) counts.held++;
        [side,entry,stop,t1,t2,+(open && side === 1),+(open && side === -1)].forEach((v,k)=>check(4+k,v));
    }
    assert.equal(counts.candidates,320);
    if (enabled) assert(counts.wideBuys && counts.boundary && counts.wideCandidates);
    console.log(counts);
}
run(true).then(()=>run(false)).catch(error=>{console.error(error);process.exitCode=1;});
