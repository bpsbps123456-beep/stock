"""일별 경로를 포함해 네트워크 없이 열리는 비교표를 만든다."""
import json
from followup import *

check_extra()
a = Switch('lag1')
d,b,g = accel()
switch = {arm.name:v[0] for arm,v in zip(D.ARMS,a.original(check=False).values())}
t = timed(a)
switch.update({'첫 거래 가능 시점 → 개장 10분 뒤':t['10_first_ten_100'][0],
               '정규장 시가 → 개장 10분 뒤':t['10_open_ten_100'][0],
               '한국 17시 이후 → 개장 10분 뒤':t['10_pm_ten_100'][0]})
early = {'공식 · 다음 시가':b['official'][0],'실험 탭 · 급등 먼저 팔기':b['tab'][0],
         '7~10% 급등 먼저 팔기':g['7_any_0'][0],'5~8% · 20분 뒤':g['5_any_20'][0],
         '첫 5분 하락만 먼저 팔기':g['5_down_0'][0], '역변동성 비중':weighting()['5_inv_0'][0]}

def pack(days,series,chosen,base,tip):
    return dict(days=list(days),series={k:v.round(12).tolist() for k,v in series.items()},chosen=chosen,base=base,tip=tip)

data = [pack(a.d,switch,[14,15,12,13,0],13,
             '개장 10분 뒤 매도하는 후보들은 SOXS판 최근 10건 승률이 50% 이하이고 평균 손익도 0 이하인 날에만 SOXL을 직접 보유합니다. 미국 동부 09시 40분에 보유를 끝냅니다. 이 조건은 11월에는 하루, 12월에는 12거래일 동안 충족됐습니다.'),
        pack(d,early,[0,1,2,3],1,'미국 진입일 기준입니다. 실험 탭은 전날 5·6·7·8% 문턱을 넘긴 비율만큼 산 날 먼저 팔고, 나머지는 다음 거래일 시가로 평가합니다.')]
html = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>실험 탭 수익률 비교 · 2026년 하반기</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f9;color:#172940;font:15px/1.55 system-ui,sans-serif;margin:0;word-break:keep-all}
main{max-width:1060px;margin:auto;padding:30px 18px}header{color:#206a67;font-weight:700;letter-spacing:.06em}
h1{font-size:clamp(24px,4vw,36px);margin:8px 0}p{margin:8px 0 16px;color:#485b71}
section{background:white;border:1px solid #d9e2ed;border-radius:15px;padding:20px;margin:16px 0}
nav,.flex{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,select{font:inherit;font-weight:600;border:1px solid #bacbdb;padding:7px 12px;border-radius:8px;background:white;color:#183149;cursor:pointer}
button[aria-pressed=true]{background:#17384f;color:white;border-color:#17384f}label{cursor:pointer}
canvas{width:100%;height:310px;display:block}input[type=range]{width:100%;accent-color:#16786e}
table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;text-align:right}td,th{padding:8px;border-bottom:1px solid #e4e9ef}td:first-child,th:first-child{text-align:left}
small,footer{color:#54677d;font-size:13px}#keys{margin-top:16px}#keys label{background:#f2f6fa;padding:5px 8px;border-radius:6px;font-size:14px}
#stamp{font-weight:650;margin-top:16px}#warn{color:#964624}details{margin-top:12px}summary{cursor:pointer}
@media(max-width:600px){main{padding:18px 9px}section{padding:12px}td,th{font-size:12px;padding:6px 3px}canvas{height:250px}button,select{font-size:13px;padding:6px 8px}td:first-child{max-width:105px}}
</style><main>
<header>GBRC　/　2026.12.26　·　연구용</header>
<h1>실험 탭 수익률과 낙폭</h1>
<p>7월부터 이어 온 계좌를 선택한 구간 첫날 직전에 0%로 맞췄습니다. 비용 0% 기준의 과거 재구성입니다. 12월 28일부터 시작하는 종이 기록은 포함하지 않았습니다.</p>
<nav><button id="s">SOXS · SOXL 갈아타기</button><button id="e">급등 종목 먼저 팔기</button></nav>
<section><div class="flex">
<select id="period" aria-label="비교 기간"><option value="07">7월 이후</option><option value="10">4분기</option><option value="11" selected>11월 이후</option><option value="nov">11월만</option><option value="12">12월만</option><option value="12-16">12월 16일 이후</option></select>
<button id="ret">누적 수익률</button><button id="dd">고점 대비 낙폭</button>
<label><input type="checkbox" id="trim">후보 우위 상위 3일 제외</label></div>
<p id="note"></p><small id="warn"></small>
<canvas id="plot" aria-label="일별 수익률 또는 낙폭 비교"></canvas>
<input type="range" id="day" min="0" value="0" aria-label="확인 날짜">
<div id="stamp"></div>
<table><thead><tr><th>방법</th><th>하루</th><th>누적</th><th>최대낙폭</th></tr></thead><tbody id="body"></tbody></table>
<details><summary>비교할 방법 고르기</summary><div class="flex" id="keys"></div></details>
</section><footer id="foot"></footer>
</main><script>
const data=DATA, el=id=>document.getElementById(id),colors=['#00756d','#ac4e1f','#6751c7','#2569b0','#546371','#b04474','#7c6811'];
let group=0,drawdown=false,active=[],rows=[],indices=[];
const pct=x=>(x>0.0000001?'+':'')+(x*100).toFixed(2)+'%';
function init(g){
 group=g;const v=data[g];active=v.chosen.slice();el('trim').checked=false;
 el('s').setAttribute('aria-pressed',!g);el('e').setAttribute('aria-pressed',!!g);
 el('keys').replaceChildren();el('foot').textContent=v.tip;
 Object.keys(v.series).forEach((name,i)=>{const label=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.checked=active.includes(i);
 box.onchange=()=>{if(!box.checked&&active.length===1){box.checked=true;return}active=box.checked?[...active,i]:active.filter(z=>z!==i);update()};
 label.append(box,name);el('keys').append(label)});update()
}
function update(){
 const v=data[group],names=Object.keys(v.series),p=el('period').value;
 indices=v.days.map((d,i)=>i).filter(i=>p==='nov'?v.days[i].startsWith('2026-11'):v.days[i]>='2026-'+p);
 const bench=names[v.base],test=names[group?2:14],gap=i=>v.series[test][i]-v.series[bench][i];
 const drop=el('trim').checked?[...indices].sort((i,j)=>gap(j)-gap(i)||j-i).slice(0,3):[];
 indices=indices.filter(i=>!drop.includes(i));
 el('note').textContent=v.days[indices[0]]+' ~ '+v.days[indices.at(-1)]+' · '+indices.length+'거래일 · 날짜 막대를 움직이면 해당일까지의 성적을 확인할 수 있습니다.';
 el('warn').textContent='제외 기준은 '+test+' 방식의 하루 수익률에서 '+bench+' 방식의 수익률을 뺀 값입니다.'+(drop.length?' 제외일 '+drop.map(i=>v.days[i].slice(5)).join(', '):'');
 rows=active.map((k,i)=>{let nav=1,peak=1,worst=0;return {name:names[k],color:colors[i%colors.length],path:indices.map(j=>{const r=v.series[names[k]][j];nav*=1+r;peak=Math.max(peak,nav);const dd=nav/peak-1;worst=Math.min(dd,worst);return {r,cum:nav-1,dd,worst}})}});
 el('day').max=indices.length-1;el('day').value=indices.length-1;render()
}
function render(){
 const i=+el('day').value,v=data[group],cv=el('plot'),w=cv.clientWidth,h=cv.clientHeight,dpr=devicePixelRatio||1;
 cv.width=w*dpr;cv.height=h*dpr;const c=cv.getContext('2d');c.scale(dpr,dpr);
 el('ret').setAttribute('aria-pressed',!drawdown);el('dd').setAttribute('aria-pressed',drawdown);
 const mode=drawdown?'dd':'cum',vals=rows.flatMap(r=>r.path.map(p=>p[mode]));
 const lo=Math.min(0,...vals),hi=Math.max(0,...vals),span=Math.max(.001,hi-lo),x=j=>53+(w-76)*(j+1)/indices.length,y=a=>18+(h-52)*(hi-a)/span;
 c.font='12px system-ui';c.textAlign='right';for(let j=0;j<=4;j++){const a=hi-span*j/4;c.fillStyle='#465b71';c.fillText((a*100).toFixed(1)+'%',49,y(a)+4);c.strokeStyle='#e2eaf1';c.beginPath();c.moveTo(53,y(a));c.lineTo(w-18,y(a));c.stroke()}
 c.textAlign='center';const ticks=w<550?3:6;for(let j=0;j<ticks;j++){const k=Math.round(j*(indices.length-1)/(ticks-1));c.fillText(v.days[indices[k]].slice(5),x(k),h-8)}
 c.strokeStyle='#758aa0';c.beginPath();c.moveTo(x(i),12);c.lineTo(x(i),h-30);c.stroke();
 el('stamp').textContent=v.days[indices[i]]+' 기준';el('body').replaceChildren();
 rows.forEach((r,j)=>{c.strokeStyle=r.color;c.lineWidth=j<2?2.8:1.8;c.setLineDash(j>=colors.length?[4,3]:[]);c.beginPath();c.moveTo(x(-1),y(0));r.path.forEach((p,k)=>c.lineTo(x(k),y(p[mode])));c.stroke();c.fillStyle=r.color;c.beginPath();c.arc(x(i),y(r.path[i][mode]),4,0,7);c.fill();const z=r.path[i],tr=el('body').insertRow();[r.name,pct(z.r),pct(z.cum),pct(z.worst)].forEach((s,k)=>{const td=tr.insertCell();td.textContent=s;if(!k){td.style.color=r.color;td.style.fontWeight='650'}})})
}
el('s').onclick=()=>init(0);el('e').onclick=()=>init(1);el('ret').onclick=()=>{drawdown=false;render()};el('dd').onclick=()=>{drawdown=true;render()};
el('day').oninput=render;el('period').onchange=el('trim').onchange=update;window.onresize=render;
el('plot').onpointermove=e=>{if(e.pointerType!=='mouse')return;el('day').value=Math.round((e.offsetX-53)/(el('plot').clientWidth-76)*indices.length)-1;render()};
init(0)
</script></html>"""
(R/'compare.html').write_bytes(html.replace('DATA',json.dumps(data,ensure_ascii=False,separators=(',',':'))).encode())
