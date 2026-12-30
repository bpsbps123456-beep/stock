"""Create a single, offline interactive view. No remote assets or API calls."""
from study import D, load, daily
import json


def render():
    a = load()
    d = daily(a)
    rows = []
    for r, (e,q) in zip(d.to_dict("records"),a.groupby("e",sort=True),strict=True):
        assert r["e"]==e
        rows.append(dict(date=e, exit=r["exit"], sector=r["sector"], locked=r["locked"],
                         stocks=q[["ticker","group","r","match"]].to_dict("records")))
    data = json.dumps(rows,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    out = PAGE.replace("__DATA__",data.replace("</","<\\/"))
    (D/"compare.html").write_text(out,encoding="utf8",newline="\n")


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>가속 상위 3 · 업종이 겹친 날</title>
<style>
*{box-sizing:border-box}body{--ink:#142b40;--sea:#00796e;--violet:#674aa6;--muted:#506577;--rule:#dae2e7;background:#f4f6f8;margin:0;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums;color:var(--ink);word-break:keep-all}
main{max-width:1080px;padding:38px 26px;margin:auto}h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,34px);letter-spacing:-.05em;margin:5px 0}h2{font-size:19px;letter-spacing:-.035em}p{color:var(--muted)}.label{font-size:12px;color:var(--sea);font-weight:750;letter-spacing:.09em}small,.small{font-size:13px;color:var(--muted)}
nav,.head,.leg,.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.head{justify-content:space-between;align-items:flex-end}.bar{justify-content:space-between}nav{margin:24px 0 14px;gap:6px}button,select{font:inherit;font-size:14px;font-weight:650;color:inherit;cursor:pointer;background:white;border:1px solid #c7d3dd;border-radius:9px;padding:8px 14px}button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}button:hover{border-color:var(--sea)}button:focus-visible,select:focus-visible{outline:3px solid #d99949}
.box,article{border-radius:15px;background:white;border:1px solid var(--rule);padding:20px 23px}article b{font-size:32px;letter-spacing:-.035em;display:block;line-height:1.4}article h2{font-size:15px}.k{color:var(--sea)}.g{color:var(--violet)}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.box{margin-top:15px}.leg{font-size:14px;font-weight:670;gap:16px}.leg span:before{content:'';display:inline-block;width:16px;height:3px;background:currentColor;margin:0 5px 4px 0}svg{display:block;width:100%;margin:10px auto 0}svg text{fill:var(--muted);font-size:12px;font-family:inherit}
#reading{margin-top:14px;padding:12px 16px;background:#eaf4f2;border-left:3px solid var(--sea);color:var(--ink);border-radius:0 8px 8px 0}.meta{font-size:14px;margin:10px 0}.case{margin-top:18px;border-top:1px solid var(--rule);padding:16px 2px 0}.case strong{color:var(--ink)}.case p{margin:5px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px}th,td{border-bottom:1px solid #e4eaef;padding:10px 7px;text-align:right}th{font-size:13px;font-weight:600;color:var(--muted);background:#f5f7f9}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}td small{display:block;font-size:12px}td b{display:block}td.in b{color:var(--violet)}tr:last-child td{border:0}tbody tr:hover{background:#f5f9fa}tr th:nth-last-child(-n+2){min-width:75px}.end{padding:18px 0}.end a{color:#00675e}.hint{display:none}
@media(max-width:750px){main{padding:20px 12px}.cards{grid-template-columns:1fr;gap:7px}article{display:grid;grid-template-columns:1fr auto;column-gap:7px;padding:12px 15px}article b{font-size:25px;grid-area:1/2/3/3;align-self:center}article small{font-size:12px}article h2{font-size:14px}.box{padding:15px 12px}.leg{font-size:12px;gap:10px}.head{gap:3px}nav button{font-size:13px;padding:7px 9px}nav{margin-top:15px}table,tbody,tr{display:block}thead{display:none}tbody tr{display:grid;grid-template-columns:repeat(3,1fr);padding:9px 0;align-items:center;border-top:1px solid var(--rule)}td{display:block;text-align:left;padding:5px 2px;border:0}td:nth-child(2){grid-column:2/4;text-align:right}td:nth-last-child(-n+2){grid-column:span 1;font-size:14px}td:last-child{grid-column:2/4;text-align:right}.hint{display:inline;font-size:12px}.small{font-size:12px}.case{font-size:14px}select{max-width:100%}}
</style></head>
<body><main><div class="label">GBRC　/　나스닥 가속　·　연구 15</div>
<header class="head"><h1>상위 3개 중 업종이 겹치면 더 올랐을까?</h1><small>미국 진입일 기준　2026.07.01 – 12.29</small></header>
<p>전일 가속 상위 3개를 시가에 같은 금액으로 매수하고 다음 거래일 시가에 매도한 결과입니다. 비용은 0%입니다.</p>
<nav id="period" aria-label="기간 선택"><button data-from="11" aria-pressed="true">11월 이후</button><button data-from="12">12월</button><button data-from="10">4분기</button><button data-from="07">7월 이후</button><button data-from="12-21">개장 전 기록 6일</button></nav>
<div class="bar"><h2>진입일당 평균 수익률</h2><span id="periodText" class="small"></span></div>
<div class="cards" id="cards" style="margin-top:10px"></div>
<p id="reading" aria-live="polite"></p>
<div class="box" id="plot"><div class="bar"><h2>업종이 겹친 날만 투자한 누적 수익률</h2>
<div class="leg"><span class="k" id="k3"></span><span class="g" id="same"></span></div></div>
<p class="small">같은 거래일에 투자한 두 방식입니다. 해당하지 않는 날은 현금으로 두고 다음 진입 때 전액을 재투자했습니다.</p>
<div id="chart"></div><p class="small" id="draw"></p></div>
<div class="box"><div class="bar"><h2>거래일별 결과</h2>
<select id="which" aria-label="표에 보일 거래일"><option value="event">업종이 겹친 날</option><option value="no">세 업종이 다른 날</option><option value="all">모든 거래일</option></select></div>
<p class="meta" id="meta"></p>
<table><thead><tr><th>진입일</th><th>겹친 업종</th><th>1위</th><th>2위</th><th>3위</th><th class="k">3개 균등</th><th class="g">동반 업종만</th></tr></thead>
<tbody id="days"></tbody></table></div>
<section class="case"><h2>별도 사례　12월 30일 미국장</h2>
<p>가속 2위 OKTA <b>+5.25%</b> · 3위 AKAM <b>+2.97%</b>. 두 종목의 09:30 → 09:54 평균은 <strong>+4.11%</strong>였습니다. 장중 상승을 보고 이번 질문이 나왔으므로 이날은 통계에 넣지 않았습니다.</p>
<p>7월 이후 업종이 겹친 57일 중 24분 수익이 이보다 높았던 날은 한 번이었습니다. 12월 10일 MU·SNDK는 개장 24분 +4.49%에서 다음 시가 −2.41%로 바뀌었습니다.</p><p>사이버보안이 겹친 과거 7일에 보안주만 다음 시가까지 보유한 평균 수익률은 <strong>−0.19%</strong>였습니다. 이 7일에는 서로 다른 보안주 조합이 포함됩니다.</p></section>
<footer class="small end">가속 탭 20개 업종 · 2026년 12월 19일 고정 분류를 앞 구간에 소급했습니다. 12월 21일 전은 재구성 120일, 이후는 개장 전 기록 6일입니다. 11월 3일 GOOG·GOOGL은 한 회사의 서로 다른 주식입니다. 이 자료는 모의 계산이며 실제 주문 결과와 다를 수 있습니다.<br>
<a href="report.md">상세 보고서</a>　<a href="review.md">Claude 검토</a>　<a href="daily.csv">일별 자료</a>　<a href="stocks.csv">종목별 가격</a>　입력 c0b63c5640fb</footer>
</main><script>
const raw=__DATA__, el=id=>document.getElementById(id);
const pct=v=>(v>0?'+':'')+v.toFixed(2)+'%', avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const md=d=>d.slice(5).replace('-','/'), pnl=(a,key)=>a.reduce((s,x)=>s*(1+x[key]/100),1)*100-100;
const rows=raw.map(d=>{let m=d.stocks.filter(s=>s.match);return {...d,n:m.length,k:avg(d.stocks.map(s=>s.r)),g:m.length?avg(m.map(s=>s.r)):null}});
let from='11', current=[], picks=[];
function draw(){
 const w=Math.max(260,Math.floor(el('chart').getBoundingClientRect().width)), h=w<480?182:224, l=47, r=14, t=14, b=28;
 const path=key=>{let y=[0];for(let d of picks)y.push((100+y.at(-1))*(1+d[key]/100)-100);return y};
 const a=path('k'),c=path('g'), range=Math.max(...a,...c)-Math.min(...a,...c);
 const step=[0.5,1,2,5,10,20,40].find(v=>v*4>=range)||50;
 const low=Math.floor(Math.min(...a,...c)/step)*step,high=Math.max(low+step,Math.ceil(Math.max(...a,...c)/step)*step);
 const X=i=>l+(w-l-r)*i/picks.length,Y=x=>t+(high-x)/(high-low)*(h-t-b);
 let s='<svg role="img" aria-label="업종 동반일에 3개 균등과 동반 종목만 투자한 누적 수익률 추이" viewBox="0 0 '+w+' '+h+'">';
 for(let q=low;q<=high;q+=step){
 s+='<text x="'+(l-9)+'" y="'+(Y(q)+4)+'" text-anchor="end">'+q+'%</text><line x1="'+l+'" x2="'+(w-r)+'" y1="'+Y(q)+'" y2="'+Y(q)+'" stroke="'+(q===0?'#99aabb':'#e9eef0')+'"/>'}
 let num=Math.min(picks.length,w<480?3:6);
 for(let j=0;j<=num;j++){let i=Math.round(picks.length*j/num);
 s+='<text x="'+X(i)+'" y="'+(h-5)+'" text-anchor="'+(j===num?'end':j===0?'start':'middle')+'">'+(i?md(picks[i-1].date):'시작')+'</text>'}
 for(let [v,color] of [[a,'#00796e'],[c,'#674aa6']]){
 s+='<polyline fill="none" stroke="'+color+'" stroke-width="2.6" stroke-linejoin="round" points="'+v.map((y,i)=>X(i)+','+Y(y)).join(' ')+'"/>';
 v.forEach((y,i)=>{if(i)s+='<circle cx="'+X(i)+'" cy="'+Y(y)+'" r="'+(i==picks.length?4:2.5)+'" fill="'+color+'"><title>'+md(picks[i-1].date)+' · '+pct(y)+'</title></circle>'})}
 el('chart').innerHTML=s+'</svg>'
}
function table(){
 const mode=el('which').value,a=current.filter(d=>mode==='all'||(mode==='event'?d.n:!d.n)).reverse();
 el('meta').textContent=a.length+'일 · 보라색은 겹친 종목입니다. 각 수익률은 다음 시가까지입니다.';
 el('days').innerHTML=a.map(d=>'<tr><td>'+md(d.date)+'<small>'+(d.locked?'개장 전 기록':'재구성')+'</small></td><td>'+(d.sector||'모두 다름')+'</td>'+
 d.stocks.map((s,i)=>'<td title="'+s.group+'" class="'+(s.match?'in':'')+'"><b><span class="hint">'+(i+1)+'위 </span>'+s.ticker+'</b>'+pct(s.r)+'</td>').join('')+
 '<td class="k"><span class="hint">3개 </span><strong>'+pct(d.k)+'</strong></td><td class="g"><span class="hint">동반 업종 </span><strong>'+(d.n?pct(d.g):'—')+'</strong></td></tr>').join('');
}
function update(){
 current=rows.filter(d=>d.date>='2026-'+from);picks=current.filter(d=>d.n);
 const other=current.filter(d=>!d.n), two=picks.filter(d=>d.n===2), both=two.filter(d=>d.stocks.filter(s=>s.match).every(s=>s.r>0));
 el('periodText').textContent=md(current[0].date)+' – '+md(current.at(-1).date)+'　'+current.length+'거래일';
 function card(title,a,key,color){return '<article><h2>'+title+'</h2><b class="'+color+'">'+pct(avg(a.map(d=>d[key])))+'</b><small>'+a.length+'일 중 '+a.filter(d=>d[key]>0).length+'일 수익 · 누적 '+pct(pnl(a,key))+'</small></article>'}
 el('cards').innerHTML=card('겹친 날 · 3개 균등',picks,'k','k')+card('겹친 날 · 동반 업종만',picks,'g','g')+card('모두 다른 날 · 3개 균등',other,'k','');
 let gap=avg(picks.map(d=>d.g-d.k));
 el('reading').textContent='동반 업종만 담으면 같은 날 3개를 담았을 때보다 평균 '+Math.abs(gap).toFixed(2)+'%p '+(gap<0?'낮았습니다.':'높았습니다.')+' 정확히 두 종목이 겹친 '+two.length+'일 중 둘 다 오른 날은 '+both.length+'일입니다.';
 el('k3').textContent='3개 균등 '+pct(pnl(picks,'k'));el('same').textContent='동반 업종만 '+pct(pnl(picks,'g'));
 let lo=picks.reduce((a,d)=>d.g<a.g?d:a),hi=picks.reduce((a,d)=>d.g>a.g?d:a);
 el('draw').textContent='동반 업종 하루 수익의 최저는 '+md(lo.date)+' '+pct(lo.g)+', 최고는 '+md(hi.date)+' '+pct(hi.g)+'입니다.';
 draw();table();
}
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{
 from=b.dataset.from;document.querySelectorAll('nav button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));update()}));
el('which').addEventListener('change',table);window.addEventListener('resize',draw);update();
</script></body></html>
"""


if __name__ == "__main__":
    render()
