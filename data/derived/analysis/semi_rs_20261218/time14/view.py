"""Generate a standalone interactive timing comparison. No tracking or live requests."""

import json

import pandas as pd

from prices import D, manifest, LOCK
from context_data import PATH
from fill_data import STAMP
from neighbors import LOCK2
from rank_books import RANKS, CHECK


def pack():
    df = pd.read_csv(D / "clocks.csv", dtype={"clock": str})
    windows = ["Nov+", "Nov", "Dec", "last5", "Q4", "trained", "Jul+"]
    modes = ["mid", "ask", "cross", "print", "replayCross"]
    payload = {}
    for window in windows:
        sub = df[df.window == window]
        assert len(sub) == 34 and sub.clock.is_unique
        payload[window] = [
            dict(
                c=x.clock,
                g=x.group[0],
                w=x.winter,
                s=x.summer,
                d=int(x.days),
                a=int(x.advanced),
                p=int(x.prints),
                q=int(x.below_cap),
                v=[round(100 * getattr(x, m), 6) for m in modes],
            )
            for x in sub.itertuples()
        ]
    a = pd.read_csv(D / "entries.csv", dtype={"clock": str})
    events = {}
    for key, sub in a[a.state.eq("advanced")].groupby("clock"):
        events[key] = [
            dict(
                day=x.e[5:],
                t=x.ticker,
                s=round(x.spread * 100, 3),
                o=x.opening,
                b=x.buy,
                x=round(x.delta_pp, 4),
                f=round(x.early_buy * 100, 1),
            )
            for x in sub.itertuples()
        ]
    table = pd.read_csv(D / "exit_grid.csv", dtype={"clock": str})
    assert not table.duplicated(["clock", "rule", "window"]).any()
    rules = table.rule.unique().tolist()
    assert len(rules) == 20
    results = {}
    starts = dict(zip(windows, ("11-01", "11-01", "12-01", "12-17", "10-01", "08-28", "07-01")))
    for window, rows in payload.items():
        results[window] = {}
        for item in rows:
            key = item["c"]
            block = table[table.window.eq(window) & table.clock.eq(key)]
            values = {
                row.rule: [round(100 * getattr(row, m), 6) for m in modes] for row in block.itertuples()
            }
            assert values["F23"] == item["v"]
            n = sum(
                r["day"] >= starts[window] and (window != "Nov" or r["day"] < "12-01")
                for r in events.get(key, [])
            )
            assert n == item["a"]
            results[window][key] = values
    weights = pd.read_csv(D / "weights.csv", dtype={"clock": str}).set_index(
        ["window", "rule", "mode", "clock", "allocation"]
    )
    mixes = {}
    for window in windows:
        part = {}
        for c in CHECK + ("OPEN",):
            part[c] = {}
            for rule in ("T1", "F23"):
                part[c][rule] = []
                for mode in ("mid", "ask"):
                    price = mode if c != "OPEN" else "mid"
                    v = [
                        round(100 * weights.at[(window, rule, price, c, k), "ret"], 6)
                        for k in ("K3", "Half", "K1")
                    ]
                    assert v[-1] == results[window][c][rule][int(mode == "ask")]
                    part[c][rule].append(v)
        mixes[window] = part
    return json.dumps(
        [payload, events, results, starts, mixes], ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>나스닥 가속 1위 · 매수 시각 비교</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f8;color:#172d42;font:15px/1.56 system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{width:min(1060px,100%);padding:34px 24px 64px;margin:auto}b,h1,h2,p{margin:0}
h1{font-size:clamp(26px,4.1vw,42px);letter-spacing:-.05em;line-height:1.3}p{color:#52657a}
.top{font-weight:750;font-size:13px;color:#246558;letter-spacing:.035em;margin-bottom:7px}header p{margin:9px 0 19px;max-width:800px}
.filters{display:flex;gap:12px;flex-wrap:wrap}.filters label{flex:1;min-width:180px;font-size:13px;font-weight:700}
select,button{font:inherit;color:inherit;cursor:pointer}select{display:block;width:100%;min-width:0;background:#fff;border:1px solid #cbd3dd;border-radius:9px;padding:10px;margin-top:4px;font-size:15px}
.kpis{display:grid;grid-template-columns:1fr 1fr 1fr;background:#112f45;color:#f5f9fd;border-radius:14px;padding:20px;margin:18px 0 12px;gap:12px}
.kpis strong{font-size:clamp(20px,3.8vw,32px);display:block;line-height:1.4}.kpis span{font-size:14px;color:#c6dee9}.kpis div{padding-left:10px}
#note{font-size:14px;min-height:43px}section{margin-top:16px;border:1px solid #dce2eb;border-radius:14px;background:white;overflow:hidden}
.row{display:grid;grid-template-columns:88px 114px 1fr 106px 86px;align-items:center;width:100%;padding:7px 20px;gap:10px;text-align:right;border:0;border-bottom:1px solid #e9eef2;background:transparent;line-height:1.55}
.row>span:first-child{text-align:left;font-weight:700}.row:last-child{border:0}.row.head{font-size:13px;background:#eff4f6;color:#52657a;font-weight:700}
.row.head>span:nth-child(3){text-align:center}.rail{height:18px;position:relative;background:linear-gradient(90deg,#f6f9fb,#fafcfd)}
.rail:after{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#bbcad8;content:""}
.rail b{display:block;position:absolute;height:10px;top:4px;border-radius:3px}
.pos{color:#ba3a28}.neg{color:#1559ab}button.row:hover{background:#f3f9fd}button.row[aria-pressed=true]{background:#e2f3ed;box-shadow:inset 4px 0 #067960}
.row.bench{background:#edf3fa}button:focus-visible{outline:3px solid #0959ad;outline-offset:-3px}
h2{font-size:18px;margin-bottom:6px}.group{padding:9px 20px;color:#1e524d;font-weight:750;background:#f2f6f5;font-size:14px}
.explain{margin-top:20px;font-size:14px}.explain p{margin-bottom:8px}.events{padding:20px}
small{display:block;color:#52657a;margin-top:6px;font-size:13px}
.links{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;font-weight:650;margin:4px 0}
.links a{text-decoration:underline;text-underline-offset:3px}
summary{cursor:pointer;font-weight:650;color:#14578d;margin:8px 0}section:target{border-color:#157063}
.sales td:nth-child(2),.sales th:nth-child(2){text-align:right}
.sales tr.focus{font-weight:700;background:#e2f3ed}
.sales th:nth-child(1){width:38%}#sales{scroll-margin-top:10px}
table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px}td,th{border-bottom:1px solid #e1e7eb;text-align:right;padding:6px}th{font-weight:650}
td:nth-child(-n+2), th:nth-child(-n+2){text-align:left}a{color:#14578d}
@media(max-width:680px){main{padding:20px 10px 40px}.filters{gap:7px}.filters label{min-width:120px}.filters label:nth-child(2){order:3;min-width:95%}select{font-size:14px;padding:8px}
.kpis{padding:14px 9px;gap:5px}.kpis div{padding:0}.kpis span{font-size:12px}.kpis strong{font-size:clamp(16px,4.7vw,25px)}.row{grid-template-columns:45px 72px 1fr 72px 42px;gap:5px;font-size:13px;padding:8px}
.row.head,.group{font-size:12px;padding:9px 8px}.rail{height:16px}.rail b{height:8px}.events{padding:12px}td,th{padding:5px 2px;font-size:12px}
#note{font-size:13px}.subprice{display:none}.explain{font-size:13px}}
@media(max-width:355px){.row{grid-template-columns:42px 65px 1fr 63px 35px;gap:3px;font-size:12px}.row.head{font-size:11px}}
</style></head><body><main>
<header><div class="top">성장기반 리서치 센터　/　나스닥 가속 14세대</div>
<h1>1위 종목을 언제 샀을 때 유리했나</h1>
<p>아래 그래프는 개장 23분에 매도를 판단합니다. 장전에는 이미 현금이 된 금액만 사용하고, 나머지는 정규장 시가에 반영했습니다. 매수 시각을 누르면 매도 방법 20개와 해당 종목을 비교할 수 있습니다.</p></header>
<div class="filters">
<label>미국 진입일<select id="period"><option value="Nov+">11월 이후 · 37일</option><option value="Nov">11월 · 20일</option><option value="Dec">12월 · 17일</option><option value="last5">최근 5일 · 12/17~23</option><option value="Q4">4분기 · 59일</option><option value="trained">8/28 이후 · 82일</option><option value="Jul+">7월 이후 · 123일</option></select></label>
<label>가격과 신호<select id="mode"><option value="0">장전 중간값 · 비용 0%</option><option value="1">장전 매도호가로 매수</option><option value="2">개장·청산까지 호가 적용</option><option value="3">해당 분 첫 체결가</option><option value="4">장중 시세 재생과 호가 적용</option></select></label>
<label>한국 시각 표시<select id="season"><option value="w">겨울 기준</option><option value="s">서머타임 기준</option></select></label></div>
<div class="kpis" aria-live="polite"><div><span id="bl"></span><strong id="bv"></strong></div><div><span id="sl"></span><strong id="sv"></strong></div><div><span>시가 대비 차이</span><strong id="dv"></strong></div></div>
<p id="note"></p>
<nav class="links"><a href="#sales">매도 비교 ↓</a><a href="#allocation">비중 비교 ↓</a><a href="#detail">종목별 기록 ↓</a></nav>
<section id="chart" aria-label="시각별 수익률과 시가 대비 차이"></section>
<small>막대는 시가 매수와의 복리 차이입니다. 붉은색은 개선, 파란색은 하락입니다. 한국 시간은 선택한 계절의 환산값입니다.</small>
<section id="sales" class="events"><h2 id="saleTitle"></h2>
<p>같은 매도 조건으로 시가에 산 경우와 비교했습니다. 매도 방법에 따라 다음 날 장전에 쓸 수 있는 현금도 달라집니다.</p>
<div id="mainSales"></div>
<details><summary>나머지 매도 방법 16개 보기</summary><div id="moreSales"></div></details>
<small>학습 판단이 양수이면 1분 뒤 전량 매도하고, 그 외에는 다음 시가에 매도합니다. 급등주 조기 매도는 전일 상승폭에 따라 나눠 팝니다. 매수와 겹치거나 매수가 더 늦으면 비교에서 뺐습니다.</small>
<nav class="links"><a href="#chart">매수 시각으로 ↑</a><a href="#detail">종목별 기록 ↓</a></nav></section>
<section id="allocation" class="events"><h2>1위 비중에 따른 차이</h2>
<p>전날 판 금액과 시가에 남은 주식을 판 금액을 각각 같은 비중으로 배분했습니다. 1위가 50%일 때는 2·3위가 각 25%입니다.</p>
<small id="priceInfo"></small><div id="mixTables"></div>
<nav class="links"><a href="#chart">매수 시각으로 ↑</a><a href="#detail">종목별 기록 ↓</a></nav></section>
<section id="detail" class="events"></section>
<div class="explain">
<h2>결과를 읽는 법</h2>
<p>2026년 12월 23일 진입분까지의 과거 모의입니다. 장전 호가는 해당 분 시작 20초 이내에 마지막으로 관측한 양방향 가격과 수량이 유효하고 가격 차이가 중간값의 1% 이내일 때 사용했습니다. 미확인 시 정규장 시가를 적용했습니다.</p>
<p>11월 이후 자료를 보고 강조한 시각입니다. 11월 27일 진입까지의 성적으로 12월 매수 규칙을 고르면 미국 동부 08:30이었고, 12월에는 시가를 넘지 못했습니다. 거래량·체결 여부와 미래 수익은 보장되지 않습니다.</p>
<p>같은 종목을 그날 시가에 매수한 기준과 비교합니다. 나스닥 상위 100의 전 거래일 가속 1위만 추적하며 기존 실험과 실제 주문을 바꾸지 않습니다.</p>
<a href="report.md">검증 보고서</a>　<a href="clocks.csv">시간별 수치</a>　<a href="entries.csv">종목별 기록</a>
</div></main>
<script>
const [data,events,exitData,starts,mixes]=PAYLOAD;
const el=id=>document.getElementById(id), fmt=(v,u='%')=>(Math.abs(v)<.005?'':v>0?'+':'−')+Math.abs(v).toFixed(2)+u;
const side=v=>Math.abs(v)<.005?'':v>0?'pos':'neg';
let chosen='0405';
const labels={D:'데이장',P:'프리장',O:'정규장 시가',R:'정규장 개장 후'};
function sales(period,mode,sel,season){
const selected=exitData[period][sel.c],ref=exitData[period].OPEN;
const baseRules=['T1','HOLD','F20','F23'],other=Object.keys(ref).filter(x=>!baseRules.includes(x));
const name=k=>k==='T1'?'급등주 먼저 팔기':k==='HOLD'?'다음 시가 보유':k[0]==='X'?'개장 '+k.slice(1)+'분 전량 매도':k.includes('at')?'23분 판단, '+k.split('at')[1]+'분 매도':k.slice(1)+'분 학습 판단';
const table=rules=>'<table class="sales"><thead><tr><th>매도 방법</th><th>시가 매수</th><th>'+sel[season]+' 매수</th><th>차이</th></tr></thead><tbody>'+rules.map(k=>{
const v=ref[k][mode],x=selected[k]?.[mode];
return '<tr class="'+(k==='F23'?'focus':'')+'"><td>'+name(k)+'</td><td>'+fmt(v)+'</td>'+(x===undefined?'<td colspan="2">시각 겹침</td>':'<td>'+fmt(x)+'</td><td class="'+side(x-v)+'">'+fmt(x-v,'%p')+'</td>')+'</tr>';
}).join('')+'</tbody></table>';
el('saleTitle').textContent=sel[season]+' 매수 · 매도 방법별 누적 수익률';
el('mainSales').innerHTML=table(baseRules);el('moreSales').innerHTML=table(other);
}
function draw(){
const period=el('period').value,m=Number(el('mode').value),season=el('season').value;
const entries=data[period],ref=entries.find(x=>x.c==='OPEN'),base=ref.v[m],sel=entries.find(x=>x.c===chosen);
el('bl').textContent=ref[season]+' 시가';el('sl').textContent=sel[season]+' 선택';el('bv').textContent=fmt(base);
el('sv').textContent=fmt(sel.v[m]);el('dv').textContent=fmt(sel.v[m]-base,'%p');
const notes=['장전은 호가 중간값이며 나머지는 1분봉 기준입니다.','장전 매수에만 매도호가를 적용했습니다.','정규장에서는 해당 분 시작 4초 뒤 매수와 2초 뒤 매도를 가정했습니다. 개장 후 지정한 분의 매수 호가가 없으면 현금으로 남겼습니다.','장전 호가 조건을 빼고 해당 분에 첫 체결이 있으면 그 가격을 적용했습니다.','IEX와 지연 통합시세를 재생해 양방향 호가를 적용했습니다. 신호가 없으면 23분 이하는 급등주 조기 매도, 그 뒤는 다음 시가 보유로 처리했습니다.'];
el('note').textContent=notes[m]+(period==='Jul+'?' 8월 28일 전 41일은 학습 중이라 기존 급등주 조기 매도 방식으로 연결했습니다.':'')+' 마지막 열은 '+(m===3?'해당 분 거래가 있었던 날입니다.':m===4?'기본 모의에서 장전 매수를 앞당긴 날입니다.':'장전 매수를 앞당긴 날입니다.');
const max=Math.max(1,...entries.map(x=>Math.abs(x.v[m]-base)));
let html='<div class="row head"><span>한국</span><span>누적</span><span>시가 대비</span><span>차이</span><span>'+(m===3?'거래':'장전')+'</span></div>',last='';
for(const x of entries){
if(x.g!==last){html+='<div class="group">'+labels[x.g]+'</div>';last=x.g}
const v=x.v[m],delta=v-base,l=48*Math.abs(delta)/max,tag=side(delta);
const info=m===3?x.p:x.g==='R'||x.g==='O'?'—':x.a;
html+='<button class="row '+(x.c==='OPEN'?'bench':'')+'" data-c="'+x.c+'" aria-pressed="'+(x.c===chosen)+'"><span>'+x[season]+'</span><span>'+fmt(v)+'</span><span aria-hidden="true" class="rail"><b style="background:'+(delta<0?'#3576c0':'#d4644b')+';width:'+l+'%;left:'+(delta<0?50-l:50)+'%"></b></span><span class="'+tag+'">'+fmt(delta,'%p')+'</span><span>'+info+'</span></button>';
}
el('chart').innerHTML=html;
sales(period,m,sel,season);
const i=m===1?1:0;
el('priceInfo').textContent=(i?'장전 매도호가 매수':'비용 0% · 장전 호가 중간값')+' 기준입니다. '+(m>1?'이 비중 비교에는 상단의 가격 방식이 적용되지 않습니다. ':'')+'세 시각은 1위의 성적을 확인한 뒤 골랐습니다.';
const subset=entries.filter(x=>mixes[period][x.c]);
el('mixTables').innerHTML=['T1','F23'].map(k=>'<table class="sales"><thead><tr><th>'+(k==='T1'?'급등주 먼저 팔기':'23분 학습 판단')+'</th><th>균등</th><th>1위 50%</th><th>1위 100%</th></tr></thead><tbody>'+subset.map(x=>'<tr class="'+(x.c===chosen?'focus':'')+'"><td>'+x[season]+(x.c==='OPEN'?' 시가':'')+'</td>'+mixes[period][x.c][k][i].map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>').join('');
const list=(events[chosen]||[]).filter(r=>r.day>=starts[period]&&(period!=='Nov'||r.day<'12-01'));
let detail='<h2>'+sel[season]+' · '+labels[sel.g]+'</h2>';
if(sel.g==='D'||sel.g==='P'){
detail+='<p>선택 기간 '+sel.d+'일 중 호가 조건을 만족한 날은 '+sel.q+'일입니다. 매수를 앞당긴 '+list.length+'일을 개장 23분 판단과 비용 0% 중간값 기준으로 표시했습니다. 8월 28일 전에는 일부만 앞당긴 날의 평균 매수가를 포함합니다.</p>';
if(list.length)detail+='<table><thead><tr><th>날짜</th><th>종목</th><th>장전 비중</th><th class="subprice">매수 평균 $</th><th class="subprice">시가 $</th><th>호가 차이</th><th>하루 차이</th></tr></thead><tbody>'+list.map(r=>'<tr><td>'+r.day+'</td><td>'+r.t+'</td><td>'+r.f+'%</td><td class="subprice">'+r.b.toFixed(3)+'</td><td class="subprice">'+r.o.toFixed(3)+'</td><td>'+r.s.toFixed(2)+'%</td><td class="'+side(r.x)+'">'+fmt(r.x,'%p')+'</td></tr>').join('')+'</tbody></table>';
}else detail+='<p>선택 기간 '+sel.d+'일 중 '+sel.p+'일에 해당 분 체결이 확인됐습니다. 매일 같은 1위 종목을 기준으로 비교했습니다.</p>';
el('detail').innerHTML=detail+'<nav class="links"><a href="#chart">매수 시각으로 ↑</a><a href="#">처음으로 ↑</a></nav>';
}
el('chart').addEventListener('click',e=>{const t=e.target.closest('button');if(!t)return;chosen=t.dataset.c;draw();el('chart').querySelector('[aria-pressed="true"]').focus({preventScroll:true})});
for(const id of ['period','mode','season'])el(id).addEventListener('change',draw);draw();
</script></body></html>
"""


if __name__ == "__main__":
    for path in (LOCK, PATH, STAMP, LOCK2, RANKS):
        manifest.verify(path)
    (D / "compare.html").write_bytes(PAGE.replace("PAYLOAD", pack()).encode())
