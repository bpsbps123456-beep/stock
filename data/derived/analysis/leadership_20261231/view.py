"""날짜와 업종을 바꿔 당시 관찰할 수 있었던 강도를 읽는 오프라인 페이지."""
import json
from study import D, load, observe, compare_turns


def build():
    tag, members, close, op=load()
    f, stocks=observe(members,close)
    turns=compare_turns(f,op)
    def records(df,keys):
        return json.loads(df[keys.split()].to_json(orient='records',force_ascii=False,double_precision=5))
    data={
        "rows":records(f,"t group n r5 r20 b5 b20 rank5 rank20 q5 q20 hits 후보 지속 약화 지속_new 후보_new"),
        "names":records(stocks,"t group ticker r5 r20 beat5 beat20"),
        "turns":records(turns[turns.method=="지속"],"t new old end5 new5 old5 diff5 end20 new20 old20 diff20")
    }
    html=PAGE.replace("@HASH@",tag).replace("@DATA@",json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False))
    (D/'observe.html').write_text(html,encoding='utf8',newline='\n')


PAGE=r"""<!doctype html>
<html lang="ko"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>주도 업종의 변화 · 2026년 하반기</title>
<style>
:root{--ink:#162c3c;--sub:#536876;--line:#dae1e5;--sea:#00685f;--orange:#a64911;--blue:#2b5791;--bg:#f3f6f7}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.55 system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1140px;padding:26px 26px 45px;margin:auto}
p,h1,h2,h3{margin:0}h1{font-size:clamp(25px,3.1vw,34px);letter-spacing:-.045em}h2{font-size:19px;letter-spacing:-.03em}
small,.sub,footer{font-size:13px;color:var(--sub)}.brand{font-size:12px;font-weight:750;letter-spacing:.1em;color:var(--sea)}
header,.row,.time,.choices,.split,.labels{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.split{justify-content:space-between}.row{margin-top:10px}.time{margin:12px 0}.choices{gap:6px}
button,select{border:1px solid #c8d3d8;color:var(--ink);background:white;font:inherit;font-size:14px;font-weight:600;padding:7px 11px;border-radius:7px;cursor:pointer}
button:hover,button.on{background:#e0f3ef;color:var(--sea);border-color:#7fbaad}button:disabled{opacity:.35;cursor:default}
input[type=range]{flex:1;min-width:120px;accent-color:var(--sea);height:24px;cursor:pointer}
.card{margin-top:15px;padding:18px 20px;border:1px solid var(--line);background:white;border-radius:13px}
#when{font-weight:bold;font-size:17px;padding:6px;min-width:144px}
.summary{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--line);overflow:hidden;border-radius:10px;margin-top:14px;border:1px solid var(--line)}
.summary div{background:white;padding:12px 17px}.summary b{display:block;font-size:13px;color:var(--sea);margin-bottom:4px}.summary div:last-child b{color:var(--orange)}
.summary p{font-weight:650;line-height:1.45}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 8px}.pair article{padding:12px 14px;border-left:4px solid var(--sea);background:#f1f8f7;border-radius:4px}
.pair article+article{border-color:var(--orange);background:#fcf6f0}
.pair select{max-width:100%;background:transparent;border:0;padding:0;font-size:16px;font-weight:750;color:var(--sea)}
.pair article+article select{color:var(--orange)}
.metric{font-size:24px;font-weight:750;letter-spacing:-.04em}
#graph{width:100%;display:block;margin-bottom:6px}#graph svg{display:block;width:100%}
.hi{color:var(--sea)}.lo{color:var(--blue)}.fade{color:var(--orange)}.bold{font-weight:750}
.tab{overflow:auto}table{width:100%;text-align:right;border-collapse:collapse;font-size:14px;white-space:nowrap}
td,th{padding:8px 9px;border-bottom:1px solid #e6ebee}th{font-size:13px;color:var(--sub);background:#f5f8f9}td:first-child,th:first-child{text-align:left}td:first-child button{font-weight:650;text-align:left;display:block;background:transparent;border:0;padding:1px 0}td:first-child button:hover{text-decoration:underline}
tr.a{background:#edf8f5}tr.b{background:#fcf5eb}tr:hover{outline:1px solid #b4c9cd;outline-offset:-1px}
.tag{font-size:12px;font-weight:700;padding:3px 6px;border-radius:5px;display:inline-block;margin-left:3px;color:var(--sea);background:#def2ec}
.tag.warn{background:#ffecdc;color:#994109}.tag.start{background:#e7effa;color:var(--blue)}
details{margin-top:10px}summary{cursor:pointer;font-weight:650;color:#254e66}details p,footer p{margin-top:7px}footer{padding:18px 4px;overflow-wrap:anywhere}
label{font-size:13px;font-weight:650}#list{margin-top:10px}#turn{border-top:1px solid var(--line);margin-top:12px;padding-top:11px}
#names{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:9px}.light{color:var(--sub);font-size:13px}
@media(max-width:680px){
main{padding:14px 10px 34px}.card{padding:13px 11px;margin-top:10px}.time{gap:5px}.time input{flex-basis:100%;order:5}
button{padding:6px 8px;font-size:13px}.summary{grid-template-columns:1fr}.summary div{padding:8px 10px;display:grid;grid-template-columns:80px 1fr;gap:3px}.summary p{font-size:14px}
.pair{gap:5px;margin-top:12px}.pair article{padding:9px 6px}.pair select{font-size:14px}.pair .sub{font-size:12px}.metric{font-size:21px}
#names{grid-template-columns:1fr}th,td{padding:7px 6px}table{font-size:13px}.tab th:first-child,.tab td:first-child{position:sticky;left:0;background:#f5f8f9;border-right:1px solid var(--line)}
td:first-child button{font-size:13px}.sub{line-height:1.5}
#list table,#list tbody{display:block}#list thead{display:none}
#list tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));align-items:center;padding:8px 5px;gap:5px 2px;border-top:1px solid var(--line)}
#list td{display:block;border:0;background:transparent;padding:0;text-align:center;font-size:13px}
#list td:first-child{position:static;grid-area:1/1/2/3;text-align:left}
#list td:first-child button{white-space:normal;line-height:1.35}
#list td:nth-child(2){grid-area:1/3/2/5;text-align:right}
#list td:nth-child(n+3)::before{display:block;font-size:11px;color:var(--sub)}
#list td:nth-child(3)::before{content:"5일 수익률"}
#list td:nth-child(4)::before,#list td:nth-child(6)::before{content:"QQQ 우위"}
#list td:nth-child(5)::before{content:"20일 수익률"}
#list td:nth-child(7){grid-column:1/5;text-align:right;color:var(--sub);font-size:11px}
#list td:nth-child(7)::before{display:inline;content:"최근 5일 중 20일 조건 충족  "}
}
</style></head>
<body><main>
<header><div><div class="brand">GBRC　/　2026 하반기 연구</div><h1>주도 업종은 어떻게 바뀌었나</h1></div><div class="sub">미국 거래일 기준 · 7월 1일~12월 30일<br>나스닥 거래대금 상위 100종목 · 고정 자료</div></header>
<section class="card" aria-label="거래일 선택">
<div class="split"><h2>그날까지 보인 흐름</h2><span id="benchmark" class="sub"></span></div>
<div class="time"><button id="prev" aria-label="이전 거래일">←</button><select id="when" aria-label="미국 거래일"></select><button id="next" aria-label="다음 거래일">→</button><input id="slider" aria-label="거래일 이동" type="range" min="0" step="1"></div>
<div class="choices" id="quick"></div>
<div class="summary" id="summary" aria-live="polite"></div>
<details><summary>후보·지속·약화는 어떻게 구분하나요?</summary>
<p>같은 업종에 3개사 이상 있어야 순위를 매깁니다. 각 회사의 최근 수익률을 구한 뒤 중앙값을 씁니다. «QQQ 우위»는 그중 QQQ를 앞선 회사 수입니다.</p>
<p><b>후보</b>　5일 수익률 중앙값이 전체 상위 3위 안이고 양수이면서, 3분의 2 이상이 QQQ를 앞섰습니다.</p>
<p><b>지속</b>　20일 수익률로 같은 조건을 오늘 충족했고, 오늘을 포함해 최근 5일 중 3일 이상 충족했습니다.</p>
<p><b>약화</b>　앞선 5일 안에 지속이었지만 오늘은 지속에서 빠졌고, 5일간 QQQ를 앞선 회사가 절반 이하입니다. 판정이 겹칠 수 있습니다.</p></details>
</section>
<section class="card"><div class="split"><h2>두 업종의 상대강도</h2><span class="sub">최근 20거래일 수익률 중앙값 − QQQ 수익률</span></div>
<div class="pair">
<article><select id="g1" aria-label="첫째 업종"></select><div id="m1"></div></article>
<article><select id="g2" aria-label="둘째 업종"></select><div id="m2"></div></article>
</div>
<div id="graph"></div>
<div class="sub">0 위는 QQQ보다 강한 구간입니다. 매일 당시 종목을 사용하며 회사가 3개 미만인 날은 선을 끊었습니다.</div>
<details id="constituents"><summary>선택한 두 업종의 종목별 수익률 보기</summary><div id="names"></div></details>
<div id="turn"></div></section>
<section class="card">
<div class="split"><h2>업종별 순위</h2><label>정렬　<select id="sort"><option value="20">20일 강세순</option><option value="5">5일 강세순</option></select></label></div>
<p class="sub">업종명을 누르면 첫째 비교 업종이 바뀝니다. 맨 끝은 최근 5일 중 20일 강세 조건을 충족한 횟수입니다.</p>
<div id="list" class="tab"></div></section>
<footer><b>관찰 시점과 한계</b>
<p>매일 미국 장후 거래까지 집계합니다. 통상 한국 시각 다음 날 오전 9시 16분(미국 서머타임), 그 외 오전 10시 16분 이후입니다. 미국 지수 편입 종목과 다릅니다. 12월에 만든 사업 분류를 과거에 적용했고 당시 명단 일부는 재구성했습니다.</p>
<p>업종의 상대적 강세를 비교하는 연구용 화면입니다. 20일간 QQQ보다 앞서도 절대 수익률은 음수일 수 있습니다. 새 지속 업종과 약화 업종이 함께 나타난 날만 사후 성과를 펼쳐 볼 수 있습니다.</p>
<p>Alpaca SIP · GBRC 거래대금 명단 · 입력 @HASH@ · 자동 갱신 없음</p></footer>
</main><script id="dataset" type="application/json">@DATA@</script><script>
const {rows,names,turns}=JSON.parse(document.querySelector('#dataset').textContent);
const $=s=>document.getElementById(s);
const dates=[...new Set(rows.map(x=>x.t))], groups=[...new Set(rows.map(x=>x.group))].sort((a,b)=>a.localeCompare(b,'ko'));
const by=new Map(dates.map(t=>[t,new Map(rows.filter(x=>x.t===t).map(x=>[x.group,x]))]));
const fmt=(x,unit='%')=>x==null?'대기':(x>0?'+':'')+x.toFixed(2)+unit;
const pp=x=>fmt(x,'%p'), color=x=>x<0?'lo':'hi', mark=x=>'<span class="'+color(x)+'">'+fmt(x)+'</span>';
function tag(r){return (r.후보?'<span class="tag start">후보</span>':'')+(r.지속?'<span class="tag">지속</span>':'')+(r.약화?'<span class="tag warn">약화</span>':'')||'—'}
const options=list=>list.map(s=>'<option>'+s+'</option>').join('');
$('when').innerHTML=options(dates);
$('g1').innerHTML=$('g2').innerHTML=options(groups);
$('g1').value='사이버보안';$('g2').value='메모리·저장장치';
$('slider').max=dates.length-1;
let idx=dates.indexOf('2026-09-16');
const visits=[['08-27','보안 급등'],['09-14','후보 등장'],['09-16','지속 확인'],['09-25','메모리 반등'],['12-22','광통신 부상'],['12-30','마지막 날']];
$('quick').innerHTML=visits.map(([dt,label])=>'<button data-date="2026-'+dt+'">'+dt.replace('-','/')+' '+label+'</button>').join('');
function graph(){
 const days=dates.slice(Math.max(0,idx-44),idx+1), w=Math.max(280,$('graph').clientWidth), h=w<600?185:214, l=w<600?37:47, rr=w-13;
 const series=[$('g1').value,$('g2').value].map(g=>days.map(t=>{const r=by.get(t).get(g);return r?r.r20-r.q20:null}));
 const all=series.flat().filter(v=>v!=null), hi=Math.max(5,Math.ceil(Math.max(0,...all)/5)*5),lo=Math.min(-5,Math.floor(Math.min(0,...all)/5)*5);
 const X=i=>days.length===1?rr:l+i*(rr-l)/(days.length-1),Y=v=>12+(hi-v)*(h-43)/(hi-lo);
 let s='<svg role="img" aria-label="선택 날짜까지 최대 45거래일의 업종별 20일 QQQ 대비 수익률 차이" viewBox="0 0 '+w+' '+h+'">';
 for(const val of [hi,0,lo]){
  s+='<path d="M'+l+' '+Y(val)+' H'+rr+'" stroke="'+(val===0?'#a1b4bc':'#e0e6ea')+'" stroke-dasharray="'+(val===0?'4 3':'0')+'"/><text x="'+(l-6)+'" y="'+(Y(val)+4)+'" font-size="11" fill="#556976" text-anchor="end">'+(val>0?'+':'')+val+'</text>';
 }
 const ticks=Math.min(days.length,Math.max(2,Math.floor((rr-l)/85)));
 for(let k=0;k<ticks;k++){
  let i=ticks===1?0:Math.round(k*(days.length-1)/(ticks-1));
  s+='<text x="'+X(i)+'" y="'+(h-8)+'" font-size="12" text-anchor="'+(i===days.length-1?'end':i===0?'start':'middle')+'" fill="#526574">'+days[i].slice(5).replace('-','/')+'</text>';
 }
 series.forEach((vals,k)=>{
  const col=['#00685f','#a64911'][k];let path='';
  vals.forEach((v,i)=>{if(v!=null)path+=((i===0||vals[i-1]==null)?'M':'L')+X(i)+' '+Y(v)+' '});
  if(path)s+='<path stroke="'+col+'" fill="none" stroke-linecap="round" stroke-width="2.6" stroke-linejoin="round" d="'+path+'"/>';
  vals.forEach((v,i)=>{if(v!=null)s+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="'+(i===days.length-1?4:3)+'" fill="'+col+'" opacity="'+(i===days.length-1||days.length===1?1:0.12)+'"><title>'+days[i]+' · '+$('g'+(k+1)).value+' '+pp(v)+'</title></circle>'});
 });
 $('graph').innerHTML=s+'</svg>';
}
function render(){
 const date=dates[idx], today=by.get(date), list=[...today.values()];
 $('when').value=date;$('slider').value=idx;$('prev').disabled=idx===0;$('next').disabled=idx===dates.length-1;
 for(const el of $('quick').children){el.classList.toggle('on',el.dataset.date===date);el.setAttribute('aria-pressed',String(el.dataset.date===date))}
 $('benchmark').textContent='QQQ　5일 '+fmt(list[0].q5)+'　·　20일 '+fmt(list[0].q20);
 $('summary').innerHTML=['후보','지속','약화'].map((key,i)=>'<div><b>'+['5일 후보','강세 지속','강세 약화'][i]+'</b><p>'+(list.filter(x=>x[key]).sort((x,y)=>i===0?x.rank5-y.rank5:x.rank20-y.rank20).map(x=>x.group).join(' · ')||'없음')+'</p></div>').join('');
 const a=$('g1').value,b=$('g2').value;prior=[a,b];
 $('names').innerHTML=[a,b].map((g,i)=>{
  const r=today.get(g);
  $('m'+(i+1)).innerHTML=r?'<div class="metric">'+pp(r.r20-r.q20)+'</div><div class="sub">20일 '+fmt(r.r20)+'　·　'+r.rank20+'위<br>QQQ 우위 '+r.b20+'/'+r.n+'개사</div>':'<p class="sub">3개사 미만 · 비교 제외</p>';
  const members=names.filter(x=>x.t===date&&x.group===g).sort((x,y)=>y.r20-x.r20);
  return '<div class="tab"><b>'+g+'</b>'+(members.length?'<table><thead><tr><th>종목</th><th>5일</th><th>20일</th></tr></thead><tbody>'+members.map(x=>'<tr><td>'+x.ticker+'</td><td>'+mark(x.r5)+'</td><td>'+mark(x.r20)+'</td></tr>').join('')+'</tbody></table>':'<p>대상 없음</p>')+'</div>';
 }).join('');
 graph();
 const sort='rank'+$('sort').value;
 $('list').innerHTML='<table><thead><tr><th>업종</th><th>관찰</th><th>5일</th><th>QQQ 우위</th><th>20일</th><th>QQQ 우위</th><th>5일 중</th></tr></thead><tbody>'+list.sort((x,y)=>x[sort]-y[sort]).map(r=>'<tr class="'+(r.group===a?'a':r.group===b?'b':'')+'"><td><button data-name="'+r.group+'">'+r[sort]+'　'+r.group+'</button></td><td>'+tag(r)+'</td><td>'+mark(r.r5)+'</td><td>'+r.b5+'/'+r.n+'</td><td>'+mark(r.r20)+'</td><td>'+r.b20+'/'+r.n+'</td><td>'+r.hits+'일</td></tr>').join('')+'</tbody></table>';
 const turn=turns.find(x=>x.t===date);
 $('turn').innerHTML=turn?'<b>이날 새로 지속을 확인한 업종</b>　'+turn.new+'<br><b>약해진 업종</b>　'+turn.old+'<details><summary>이날의 두 집단은 이후 어떻게 됐을까?</summary><p class="sub">위에서 고른 두 업종과 별도로, 이 날짜의 새 지속 업종 전체와 약화 업종 전체를 봅니다. 다음 시가부터 업종과 업종 안의 종목을 각각 같은 비중으로 비교합니다. 직전 관찰 후 5거래일 이내 중복은 뺐습니다.</p>'+[5,20].map(w=>'<p><b>'+w+'거래일 뒤</b>　'+(turn['end'+w]?'새 집단 '+fmt(turn['new'+w])+' / 이전 집단 '+fmt(turn['old'+w])+' · 차이 '+pp(turn['diff'+w]):'12월 30일까지 기간 부족')+'</p>').join('')+'</details>':'<p class="sub">이날은 새 지속 업종과 약화 업종이 함께 관찰된 기록이 없습니다.</p>';
}
function go(n){idx=Math.max(0,Math.min(dates.length-1,n));render()}
$('when').onchange=e=>go(dates.indexOf(e.target.value));$('prev').onclick=()=>go(idx-1);$('next').onclick=()=>go(idx+1);
$('slider').oninput=e=>go(+e.target.value);$('sort').onchange=render;
$('quick').onclick=e=>{if(e.target.dataset.date){$('g1').value=e.target.dataset.date==='2026-12-22'?'광통신·네트워크':'사이버보안';$('g2').value='메모리·저장장치';go(dates.indexOf(e.target.dataset.date))}};
let prior=[$('g1').value,$('g2').value];
function choose(i,name){
 const x=$('g'+i),y=$('g'+(3-i));
 if(name===y.value)y.value=prior[i-1];
 x.value=name;render();
}
$('g1').onchange=e=>choose(1,e.target.value);$('g2').onchange=e=>choose(2,e.target.value);
$('list').onclick=e=>{if(e.target.dataset.name){choose(1,e.target.dataset.name);$('g1').scrollIntoView({block:'center'})}};
window.addEventListener('resize',graph);render();
</script></body></html>"""
if __name__=="__main__":
    build()
