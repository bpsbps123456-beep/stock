// Run the shared Pine code on the original SOXL bars using PineTS 0.13.1.
// This checks the 5-minute sampling and clock, not TradingView's cross-symbol feed.
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const crypto = require("node:crypto");
const assert = require("node:assert/strict");
const { PineTS, Indicator } = require("pinets");

const root = path.join(__dirname, "../../..");
const lights = path.join(root, "soxs_lights_20261215");
const tape = fs.readFileSync(process.argv[2] || path.join(os.tmpdir(), "gbrc_r1_open_20261215/entry_soxl.csv"));
const lock = JSON.parse(fs.readFileSync(path.join(lights, "inputs_manifest.json"), "utf8"));
const file = lock.files.find(row => row.path === "temp/entry_soxl.csv");
assert.equal(crypto.createHash("sha256").update(tape).digest("hex"), file.sha256);
const rows = text => text.trim().split(/\r?\n/).slice(1).map(row => row.split(","));
const data = rows(tape.toString()).map(([t, open, high, low, close]) => {
    const openTime = Number(BigInt(t) / 1000000n);
    // The verified source only contains available price bars. Mark them present.
    return {openTime, closeTime:openTime+300000, open:+open, high:+high, low:+low, close:+close, volume:1};
});
const ref = rows(fs.readFileSync(path.join(lights, "lights.csv"), "utf8"));
const early = new Map(rows(fs.readFileSync(path.join(lights,"earlier/days.csv"),"utf8")).map(r=>[r[0],r]));
const sample = fs.readFileSync(path.join(__dirname,"soxl_early.pine.inc"),"utf8");
const direct = sample.replace(/request.security\(.+ignore_invalid_symbol=true\)/,"flSamples()")
    .replace('syminfo.ticker == "SOXS" and chart.is_standard', "true");
assert(!direct.includes("request.security("));
const script = '//@version=6\nindicator("SOXL 5m audit")\n'+direct+
    '\nplot(flSecond, "second")\nplot(flCode, "light")\nplot(flDay, "day")\nplot(flPre, "pre")\nplot(flCheck, "check")\nplot(flLive, "live")\n';
const provider = {
    getMarketData: async () => data,
    getSymbolInfo: async () => ({
        ticker:"SOXL",tickerid:"AMEX:SOXL",timezone:"America/New_York",type:"fund",
        currency:"USD",minmove:1,pricescale:100,mintick:.01,session:"extended"
    }),
};
const num = (actual, expected, label) => {
    if (expected === "") assert(!Number.isFinite(actual),label+" should be missing");
    else assert(Math.abs(actual - Number(expected))<1e-8,label+" "+actual+" vs "+expected);
};
async function run() {
    const engine = new PineTS(provider, "SOXL","5",data.length);
    const {plots} = await engine.run(new Indicator(script,{}));
    const at = new Map(data.map((b,i)=>[b.closeTime,i]));
    const get = (name,i) => plots[name].data[i].value;
    const counts = {green:0,red:0,yellow:0,gray:0};
    const colors = ["gray","green","yellow","red"];
    let previews = 0, after = 0;
    for (const [date,t,,close,,day,,pre,color] of ref) {
        const check = Number(BigInt(t)/1000000n);
        const i=at.get(check-600000);
        const first=early.get(date);
        assert.equal(get("second",i+1),0);
        assert.equal(colors[get("second",i+2)],color);
        assert(i!=null,date);
        assert.equal(get("check",i),check,date+" check");
        assert.equal(get("light",i-1),0,date+" early light");
        num(get("pre",i-1),"",date+" early pre");
        const start = at.get(check - 320*60000);
        if (start!=null && data[i-1].closeTime===check-900000) {
            num(get("live",i-1),data[i-1].close/data[start].close-1,date+" preview");
            previews++;
        }
        num(get("day",i),day,date+" day");
        num(get("pre",i),first[9],date+" pre");
        num(get("live",i),"",date+" final");
        assert.equal(colors[get("light",i)],first[11],date+" light");
        counts[first[11]]++;
        for(let j=i+1;j<data.length && data[j].closeTime<=Number(BigInt(close)/1000000n);j++){
            assert.equal(colors[get("light",j)],first[11],date+" changed");
            after++;
        }
    }
    console.log("PineTS SOXL 5m",ref.length,counts,"09:10 previews",previews,"unchanged checks",after);
}
run().catch(e=>{console.error(e.stack.slice(0,1700));process.exitCode=1;});
