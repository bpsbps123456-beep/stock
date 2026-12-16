// Optional offline replay with PineTS 0.13.1. No TradingView account or API.
const path = require("node:path");
const fs = require("node:fs");
const { Indicator, PineTS } = require("pinets");
const d = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const source = fs.readFileSync(path.join(__dirname, "soxs_atr_preview.pine"), "utf8");
const bars = (rows, width) => rows.map(([openTime,open,high,low,close,volume]) =>
    ({openTime, closeTime: openTime + width*60000, open, high, low, close, volume}));
const data = {"1":bars(d.one,1), "15":bars(d.fifteen,15)};
const provider = {
    getMarketData: async (sym,tf) => {
        if (!data[tf]) throw Error("Unknown timeframe "+tf);
        return data[tf];
    },
    getSymbolInfo: async symbol => ({ticker:"SOXS",tickerid:"SOXS",timezone:"America/New_York",
        type:"fund",currency:"USD",minmove:1,pricescale:100,mintick:.01,session:"extended"})
};
async function main() {
    const result = {};
    for (const key of ["R1", "쉬었다 간다", "안죽었다", "속지마", "오늘도 간다"]) {
        const options = {"기준 시각": d.anchor, "기존 지표":key};
        const engine = new PineTS(provider,"SOXS","1",data["1"].length);
        const {plots} = await engine.run(new Indicator(source,options));
        const cols = ["기준가","진입 3 ATR 고정","기존 손절선","확정 15분 재계산"];
        const x = cols.map(k=>plots[k].data);
        const lines = x[0].map(({time},i)=>[time,...x.map(col=>col[i].value)]);
        result[key]=lines;
        console.log(key, lines.length, lines.find(row=>row[0]>=d.anchor), lines.at(-1));
    }
    fs.writeFileSync(process.argv[3],JSON.stringify(result));
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
