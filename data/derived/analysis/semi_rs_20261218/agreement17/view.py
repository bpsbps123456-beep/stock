"""Render the study tables as a portable, offline research exhibit."""
import json
from verify import result_checks
from study import D, read


def render():
    result_checks()
    daily = read(D / "daily.csv")
    pos = read(D / "positions.csv")
    for i,r in enumerate(daily):
        r["stocks"] = [[x["ticker"], float(x["ret_pct"])] for x in pos[3*i:3*i+3]]
    metrics = {}
    for r in read(D / "summary.csv") + read(D / "controls.csv"):
        if r["rule"] not in ("main", "eq3", "ge2", "ge3", "ge4"):
            continue
        metrics["/".join(r[k] for k in ("window","group","rule"))] = {
            k: (float(r[k]) if r[k] else None)
            for k in ("days","n","hits","hit_pct","base_pct","base_down","k3_avg","k3_med","off_avg",
                      "losses","hit_gain","event_cum","full","skip","delta_pp","dd_full","dd_skip")}
    rolling = {r["window"]+"/"+r["group"]: float(r["skip20_cum"]) for r in read(D / "diagnostics.csv")}
    data = json.dumps([daily,metrics,rolling], allow_nan=False, separators=(",",":"))
    (D / "compare.html").write_text(PAGE.replace("__INPUT__",data.replace("</","<\\/")),
                                    encoding="utf8", newline="\n")


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>하락 예상이 겹친 날 · 가속 상위 3</title>
<meta name="description" content="미국 2026년 하반기 127거래일의 QQQ와 SOXX 방향 예측 및 나스닥 가속 수익률 비교">
<style>
*{box-sizing:border-box}body{--ink:#152f43;--accent:#006959;--line:#d6e1e5;--sub:#506575;--plus:#b23e27;--minus:#2058a0;
color:var(--ink);background:#f3f6f7;margin:0;font:15px/1.52 system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:32px 32px 44px}h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.05em;line-height:1.3;margin:7px 0}
h2{font-size:18px;letter-spacing:-.04em}p,small,label{font-size:14px;color:var(--sub)}.tag{color:var(--accent);font-size:12px;letter-spacing:.06em;font-weight:800}
.head,.ctrl,.stats,.leg,.group{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.head,.ctrl{justify-content:space-between}
.ctrl{margin:22px 0 14px}.group{gap:4px}button,select{padding:0 14px;min-height:44px;font:inherit;font-weight:640;color:var(--ink);border:1px solid var(--line);background:white;border-radius:8px;cursor:pointer;transition:background .14s,transform .14s}
button:hover,select:hover{background:#e4f0ee}button:active{transform:translateY(1px)}button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
:focus-visible{outline:3px solid #c76318;outline-offset:2px}label{display:flex;align-items:center;gap:10px}
.panel{padding:20px 22px;border-radius:12px;background:white;border:1px solid var(--line);margin-top:14px}
.stats{gap:0;align-items:stretch}.stats div{flex:1;padding-left:22px;border-left:1px solid var(--line)}
.stats div:first-child{border-left:0;padding-left:0}.stats span{font-weight:660;font-size:14px}.stats b{display:block;font-size:clamp(23px,2.4vw,32px);letter-spacing:-.04em}
.stats small{font-size:13px;display:block}.note{border-top:1px solid var(--line);padding-top:13px;margin-top:16px;line-height:1.7}
.leg{font-size:14px}.leg strong:first-child{color:var(--accent)}.leg strong:before{content:"";display:inline-block;width:20px;border-top:3px solid;margin:0 6px 4px 0}.leg strong+strong:before{border-top-style:dashed}
#chart svg{width:100%;display:block}#chart{margin-top:12px}.pos{color:var(--plus)}.neg{color:var(--minus)}
table{border-collapse:collapse;margin-top:12px;width:100%;font-size:14px}th,td{border-bottom:1px solid #e4eaef;padding:11px 9px;text-align:right}
th{font-weight:600;background:#f4f7f8;color:var(--sub)}td:first-child,th:first-child{text-align:left}td small{display:block;font-size:12px}
tr:last-child td{border:none}.active{background:#e8f5f1}.left{display:flex;gap:12px;flex-wrap:wrap;font-size:13px}
#dates td:last-child,#dates th:last-child{text-align:left;padding-left:18px}.votes{letter-spacing:1px;font-weight:700}
.meta{margin-top:9px}footer{margin:22px 3px 0}footer p+p{margin-top:6px}.empty{padding:18px 0 0}
@media(max-width:890px){main{padding:22px 18px}.stats div{padding-left:12px}.panel{padding:16px}.ctrl{justify-content:flex-start}
.group{flex:1;white-space:nowrap}.group button{flex:1}button,select{font-size:14px;padding:0 10px}.left{display:grid;gap:0}}
@media(max-width:760px){.stats{display:grid;grid-template-columns:1fr 1fr;gap:16px 8px}.stats div:nth-child(3){padding:0;border:0}
#dates thead{display:none}#dates tr{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--line);padding:11px 0;gap:6px}
#dates td{padding:0!important;border:none;text-align:left}#dates td:nth-child(4){grid-area:1/2;text-align:right}
#dates td:last-child{grid-column:1/-1}#dates td:nth-child(2):before{content:"QQQ  "}#dates td:nth-child(3):before{content:"SOXX  "}
#dates td:first-child small,#dates td:nth-child(4) small{display:inline;margin-left:5px}.left{display:flex;gap:10px}.head h2{font-size:17px}
#compare th,#compare td{padding:8px 3px;font-size:13px}#compare th:nth-child(4),#compare td:nth-child(4){display:none}.leg{gap:8px;font-size:13px}}
@media(max-width:600px){main{padding:17px 10px}.panel{padding:15px 12px}.ctrl{gap:7px}label{width:100%}select{flex:1}.group{width:100%;flex:auto}
.stats span,.stats small{font-size:12px}.stats b{font-size:24px}#compare td small{font-size:11px}.left{gap:6px;font-size:12px}.note,p,small{font-size:13px}
#compare th:nth-child(5),#compare td:nth-child(5){display:none}#dates td{font-size:13px}#dates td:nth-child(4) small{display:block}.tag{font-size:11px}}
@media(prefers-reduced-motion:reduce){*{transition:none}}
</style></head>
<body><main>
<header><div class="head"><div class="tag">GBRC　/　나스닥 가속　·　연구 17</div><small>2026.07.01 – 12.30　미국 진입일</small></div>
<h1>하락 예상이 겹친 날, <span style="display:inline-block">가속 상위 3종목의 성적</span></h1>
<p>ETF는 전일 종가부터 당일 종가까지, 세 종목은 당일 시가부터 다음 거래일 시가까지 같은 금액으로 보유한 결과입니다. 비용은 0%입니다.</p></header>
<div class="ctrl">
<label>기간<select id="period">
<option value="Nov+">11월 이후</option><option value="Dec">12월</option><option value="last20">최근 20일</option><option value="Q4">4분기</option>
<option value="Jul+">7월 이후</option><option value="Jul-Oct">7~10월</option>
<option value="2026-07">7월</option><option value="2026-08">8월</option><option value="2026-09">9월</option><option value="2026-10">10월</option><option value="2026-11">11월</option>
</select></label>
<div class="group" role="group" aria-label="대상 ETF" id="fund"><button data-key="QQQ">QQQ</button><button data-key="SOXX">SOXX</button><button data-key="BOTH">두 ETF 동시</button></div>
<div class="group" role="group" aria-label="하락 표수" id="threshold"><button data-key="ge2">2표 이상</button><button data-key="ge3">3표 이상</button><button data-key="ge4">4표 전부</button></div>
</div>
<section class="panel" aria-label="선택한 조건의 성적" aria-live="polite"><div class="stats" id="stats"></div><p id="note" class="note"></p></section>
<section class="panel"><div class="head"><h2>신호일에 쉬었을 때의 누적 수익률</h2><div class="leg" id="legend"></div></div>
<div id="chart"></div><p id="risk"></p></section>
<section class="panel"><div class="head"><h2>표수별 적중과 손익</h2><small>2표 이상에는 2 대 2로 갈린 날도 포함됩니다.</small></div>
<table id="compare"><thead><tr><th>하락 예상</th><th>적중률</th><th>가속 평균</th><th>가속 손실</th><th>해당일 복리</th><th>쉬면 생긴 차이</th></tr></thead><tbody></tbody></table>
<p class="meta" id="explain"></p></section>
<section class="panel"><div class="head"><h2 id="title">신호일 내역</h2><label>날짜 필터<select id="filter"><option value="all">모든 신호일</option>
<option value="match">적중일</option><option value="miss">빗나간 날</option><option value="gain">적중했지만 가속 수익</option><option value="loss">가속 손실일</option></select></label></div>
<p class="meta">화살표 순서는 유사 3개 연도, 전체 연도, 변화량, 연말 기준입니다. 가로선은 보류입니다. 필터는 아래 내역에만 적용됩니다.</p>
<table id="dates"><thead><tr><th>진입일</th><th>QQQ</th><th>SOXX</th><th>가속 상위 3</th><th>각 종목 수익률</th></tr></thead><tbody></tbody></table><p class="empty" id="empty"></p></section>
<footer><p>예상에 쓴 가격은 진입일 직전 거래일 종가까지입니다. 네 방식이 같은 과거 가격을 사용하므로 각 표는 독립적이지 않습니다. 두 ETF 동시는 각각 문턱을 넘고 두 ETF가 모두 하락해야 적중입니다.</p>
<p>공식 가속 순위는 120일을 재현했고 7일은 개장 전에 기록했습니다. 하락 합의는 전부 과거 재현입니다. 12월 31일 진입은 집계에서 제외했습니다.</p></footer>
</main>
<script>
const [daily,results,rolling]=__INPUT__;
const el=id=>document.getElementById(id);
let group='QQQ',rule='ge3';
const fmt=(v,prec=2,unit='%',sign=true)=>v==null?'—':(sign&&v>0?'+':'')+Number(v).toFixed(prec).replace('-','−')+unit;
const acc=v=>fmt(v,1,'%',false), point=v=>fmt(v,2,'%p');
const color=v=>v==null?'':v>0?'pos':v<0?'neg':'';
const show=v=>'<b class="'+color(v)+'">'+fmt(v)+'</b>';
const matches=(r,check)=> (group==='BOTH'?['QQQ','SOXX']:[group]).every(f=>check(r,f));
const signal=r=>matches(r,(r,f)=>+r[f+'_votes']>=+rule[2]);
const hit=r=>matches(r,(r,f)=>+r[f+'_pct']<0);
const date=d=>d.slice(5).replace('-','/');
const choose=w=>w==='Jul+'?daily:w==='Nov+'?daily.slice(-41):w==='Q4'?daily.slice(-63):w==='last20'?daily.slice(-20):
  w==='Jul-Oct'?daily.slice(0,86):daily.filter(r=>r.entry.startsWith(w==='Dec'?'2026-12':w));
const subjects={QQQ:'QQQ 하락',SOXX:'SOXX 하락',BOTH:'두 ETF 동반 하락'};
function graph(rows,m){
 const W=Math.max(260,el('chart').clientWidth),H=W<500?178:208;
 const all=[0],cash=[0];
 for(const r of rows){
   all.push((100+all.at(-1))*(1+r.k3/100)-100);
   cash.push((100+cash.at(-1))*(signal(r)?1:1+r.k3/100)-100);
 }
 const ext=[...all,...cash],step=Math.max(1,Math.ceil((Math.max(...ext)-Math.min(...ext))/4));
 const low=Math.floor(Math.min(...ext)/step)*step,high=Math.ceil(Math.max(...ext)/step)*step;
 const x=i=>47+(W-56)*i/rows.length,y=v=>12+(H-44)*(high-v)/(high-low);
 let svg='<svg viewBox="0 0 '+W+' '+H+'" aria-label="누적 수익률. 매일 보유 '+fmt(m.full)+', 신호일에 현금 '+fmt(m.skip)+'" role="img">';
 for(let v=low;v<=high;v+=step){
   svg+='<line x1="45" y1="'+y(v)+'" x2="'+(W-7)+'" y2="'+y(v)+'" stroke="'+(v?'#e0e8eb':'#96a7b2')+'"/>'+
        '<text text-anchor="end" x="39" y="'+(y(v)+4)+'" fill="#506575" font-size="12">'+v+'%</text>';
 }
 const n=W<470?3:6;
 for(let j=0;j<n;j++){
   const i=Math.round(j*(rows.length-1)/(n-1));
   svg+='<text x="'+x(i+1)+'" text-anchor="'+(!j?'start':j===n-1?'end':'middle')+'" y="'+(H-6)+'" fill="#506575" font-size="12">'+date(rows[i].entry)+'</text>';
 }
 for(const [arr,c,d] of [[cash,'#006959',''],[all,'#152f43','5 4']]){
   svg+='<polyline points="'+arr.map((v,i)=>x(i)+','+y(v)).join(' ')+'" stroke="'+c+'" fill="none" stroke-linejoin="round" stroke-width="2.5" stroke-dasharray="'+d+'"/>';
 }
 rows.forEach((r,i)=>{
   svg+='<rect x="'+x(i)+'" y="0" width="'+(x(1)-x(0))+'" height="'+(H-23)+'" fill="transparent"><title>'+date(r.entry)+' 진입 · 매일 '+fmt(all[i+1])+' · 신호일 현금 '+fmt(cash[i+1])+'</title></rect>';
 });
 el('chart').innerHTML=svg+'</svg>';
}
function details(ev){
 const f=el('filter').value;
 const dates=ev.filter(r=>({all:true,match:hit(r),miss:!hit(r),gain:hit(r)&&+r.k3>0,loss:+r.k3<0})[f]).reverse();
 el('title').textContent='신호일 내역　'+dates.length+'일';
 const cell=(r,s)=>'<td>'+fmt(r[s+'_pct'])+'<small class="votes">'+r[s+'_pattern'].replaceAll('D','↓').replaceAll('U','↑').replaceAll('.','–')+'</small></td>';
 el('dates').hidden=dates.length===0;
 el('empty').hidden=dates.length!==0;
 el('empty').textContent=ev.length?'이 필터에 해당하는 날이 없습니다.':'선택한 조건이 발생하지 않았습니다.';
 el('dates').tBodies[0].innerHTML=dates.map(r=>'<tr><td><strong>'+date(r.entry)+'</strong><small>'+(hit(r)?'적중':'빗나감')+'</small></td>'+
   cell(r,'QQQ')+cell(r,'SOXX')+'<td>'+show(r.k3)+'<small>'+date(r.exit)+' 청산</small></td><td><div class="left">'+
   r.stocks.map(([s,v])=>'<span>'+s+' '+fmt(v)+'</span>').join('')+'</div></td></tr>').join('');
}
function render(){
 const w=el('period').value,rows=choose(w),v=rows.filter(signal),key=w+'/'+group;
 const m=results[key+'/'+rule];
 for(const [id,value] of [['fund',group],['threshold',rule]]){
   for(const b of el(id).children)b.setAttribute('aria-pressed',String(b.dataset.key===value));
 }
 const stat=(label,value,sub)=>'<div><span>'+label+'</span>'+value+'<small>'+sub+'</small></div>';
 el('stats').innerHTML=stat('하락 적중률','<b>'+acc(m.hit_pct)+'</b>',m.n?m.hits+' / '+m.n+'일 적중':'신호 없음')+
   stat('기간 중 하락 빈도','<b>'+acc(m.base_pct)+'</b>',m.base_down+' / '+m.days+'일 하락')+
   stat('신호일 가속 평균',show(m.k3_avg),m.n?'손실 '+m.losses+' / '+m.n+'일':'표본 없음')+
   stat('그 외 가속 평균',show(m.off_avg),'나머지 '+(m.days-m.n)+'일');
 el('note').textContent=date(rows[0].entry)+' – '+date(rows.at(-1).entry)+'　'+
   (m.n?subjects[group]+'을 예상한 '+m.n+'일 중 '+m.hits+'일이 맞았습니다. '+(m.hits?'그중 가속이 오른 날은 '+m.hit_gain+'일입니다. ':'')+
   '신호일에만 투자한 복리 수익률은 '+fmt(m.event_cum)+'입니다.':'해당하는 신호가 없어 적중률과 평균을 계산하지 않았습니다.');
 el('legend').innerHTML='<strong>신호일 현금 '+fmt(m.skip)+'</strong><strong>매일 보유 '+fmt(m.full)+'</strong>';
 graph(rows,m);
 el('risk').textContent='매일 보유 대비 '+point(m.delta_pp)+'　·　최대 낙폭은 매일 보유 '+fmt(m.dd_full)+', 신호일 현금 '+fmt(m.dd_skip)+'입니다.'+
   (rule==='ge3'?'　직전 청산 20건에서 신호일 평균이 음수이고 다른 날보다 낮을 때만 쉬면 누적 '+fmt(rolling[key])+'입니다.':'');
 el('compare').tBodies[0].innerHTML=['main','ge2','ge3','eq3','ge4'].map((item,i)=>{
   const s=results[key+'/'+item];
   return '<tr class="'+(rule===item?'active':'')+'"><td>'+['유사 3년만','2표 이상','3표 이상',group==='BOTH'?'최솟값 3표':'정확히 3표','4표 전부'][i]+'</td><td>'+acc(s.hit_pct)+'<small>'+
     (s.n?s.hits+' / '+s.n+'일':'0일')+'</small></td><td>'+show(s.k3_avg)+'</td><td>'+(s.n?s.losses+'일':'—')+'</td><td>'+fmt(s.event_cum)+'</td><td>'+(s.n?point(s.delta_pp):'—')+'</td></tr>';
 }).join('');
 el('explain').textContent='유사 3년만은 기존 방식 하나로 하락을 예상한 날입니다. 표의 조건은 서로 겹칩니다.'+
   (group==='BOTH'?' 두 ETF의 하락 표수 중 작은 값이 3표면 최솟값 3표로 집계했습니다.':'');
 details(v);
}
for(const id of ['fund','threshold']){
 el(id).onclick=e=>{
   if(!e.target.dataset.key)return;
   if(id==='fund')group=e.target.dataset.key;else rule=e.target.dataset.key;
   el('filter').value='all';render();
 };
}
el('period').onchange=()=>{el('filter').value='all';render()};
el('filter').onchange=render;
window.addEventListener('resize',render);
render();
</script></body></html>
"""


if __name__ == "__main__":
    render()
