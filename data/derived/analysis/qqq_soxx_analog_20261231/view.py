"""Write a portable day-by-day view with no network calls or external assets."""
import json
import pandas as pd

from model import D, FUNDS, source, annual, rank
from capture import manifest


def render():
    for name in ("before", "backcast", "inputs", "forecast"):
        manifest.verify(D/(name+"_manifest.json"))
    px = source("2026-12-30")
    daily = pd.read_csv(D/"daily.csv")
    result = {}
    for symbol in FUNDS:
        history = annual(px, symbol)
        for r in daily[daily.fund.eq(symbol)].itertuples():
            ranks = rank(history, r.date)
            assert r.years.split() == [str(a[0]) for a in ranks[:3]]
            when = result.setdefault(r.date, {"prev": r.through})
            when[symbol] = dict(
                flag=r.main, delta=r.change, end=r.end, all=r.all_years,
                obs=int(r.actual) if pd.notna(r.actual) else None,
                pct=round(r.return_pct, 5) if pd.notna(r.return_pct) else None,
                ranks=[[str(d), round(c, 5), round(ret, 5)] for _, d, c, ret in ranks])
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (D/"compare.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8", newline="\n")


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>닮은 해의 다음 날 · QQQ와 SOXX</title>
<style>
:root{--ink:#172d40;--slate:#516678;--rule:#d7e2e9;--paper:#f2f6f8;--green:#006c61;--down:#1a5baf;--up:#b53834}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,sans-serif;color:var(--ink);background:var(--paper);word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:32px 24px}h1,h2,h3,p{margin:0}p,small,footer{color:var(--slate)}h1{font-size:clamp(25px,4.5vw,35px);letter-spacing:-.05em;line-height:1.25;margin:7px 0}h2{font-size:20px;letter-spacing:-.035em}h3{font-size:16px}.label{font-size:12px;color:var(--green);font-weight:750;letter-spacing:.06em}
nav,.line,.between,.switch{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.between{justify-content:space-between}nav{margin:20px 0 12px}button,select{font:inherit;font-size:14px;font-weight:630;min-height:38px;border:1px solid #b9cbd6;color:var(--ink);border-radius:8px;background:#fff;padding:7px 12px;cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}button:disabled{opacity:.42;cursor:default}button:not(:disabled):hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #e5a131;outline-offset:2px}nav label{cursor:pointer;font-size:14px;display:flex;gap:5px;align-items:center;margin-left:auto}input{accent-color:var(--green);width:17px;height:17px}#asof{font-size:14px;margin-bottom:13px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.tile,.sheet{padding:19px 21px;background:white;border:1px solid var(--rule);border-radius:15px}.tile h2{font-size:23px;letter-spacing:-.03em}.tile h2 span{font-size:15px;font-weight:560}.outcome{background:#f0f5f8;color:#24445e;font-weight:680;padding:5px 10px;border-radius:7px;font-size:14px}
.vote{font-size:27px;line-height:1.7;font-weight:765;letter-spacing:-.045em}.vote small{font-size:14px;font-weight:570;letter-spacing:0;margin-left:9px}
.pos{color:var(--up)}.neg{color:var(--down)}.zero{color:var(--slate)}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:right;padding:6px 0;border-bottom:1px solid #e8eef1}th{font-weight:540;color:var(--slate);font-size:13px}td:first-child,th:first-child{text-align:left}td:last-child{font-weight:675}.analog{margin:7px 0 10px}.analog td:nth-child(2){width:41%}.track{display:inline-block;position:relative;background:#ebf2f4;width:56%;height:8px;border-radius:3px;vertical-align:2px;margin-right:6px;overflow:hidden}.track:after{content:'';position:absolute;left:50%;height:100%;width:1px;background:#9fadc0}.track i{display:block;position:absolute;height:100%;background:#167a71}.extra{cursor:pointer;color:var(--green);font-weight:600;font-size:14px}.sub{font-size:13px;color:var(--slate)}.tests{margin:11px 0 0;font-size:14px;display:grid;grid-template-columns:1fr auto;gap:4px}.tests dt{color:var(--slate)}.tests dd{margin:0;text-align:right;font-weight:640}
.sheet{margin-top:16px}.switch{gap:5px}.switch button{font-weight:610;min-height:34px;padding:5px 10px}.scores{margin-top:12px;display:grid;gap:16px;grid-template-columns:1fr 1fr}.rate{font-size:24px;font-weight:735;color:var(--green)}.rate small{font-size:14px;font-weight:500}.meter{height:10px;background:linear-gradient(90deg,#eef3f5 49.9%,#bccbd8 50% 50.2%,#eef3f5 50.3%);border-radius:4px;position:relative;margin:7px 0 11px}.meter i{display:block;height:100%;background:#188578;border-radius:4px}.meter b{width:3px;position:absolute;top:-3px;height:16px;background:#243e57;outline:1px solid white}
.summary{padding-top:12px;margin-top:14px;border-top:1px solid var(--rule);font-size:14px}.months{margin-top:13px}.months table{font-size:13px}footer{font-size:13px;margin:15px 0 0}a{color:var(--green);font-weight:600}summary{cursor:pointer}details>p{padding-top:6px}
@media(max-width:780px){.grid,.scores{grid-template-columns:1fr}main{padding:20px 14px}nav label{margin-left:0}.sheet,.tile{padding:15px}.vote{font-size:23px}.scores{gap:18px}}
@media(max-width:420px){.track{width:33%}.tile,.sheet{padding:13px}table{font-size:13px}button,select{padding:6px 9px}main{padding:15px 10px}.tile h2{font-size:20px}.outcome{font-size:13px}.switch{gap:4px}.switch button{font-size:13px;padding:5px 8px}}
@media print{main{padding:0}nav button,nav label,.switch button:not([aria-pressed=true]){display:none}.sheet,.tile{break-inside:avoid}.grid,.scores{grid-template-columns:1fr 1fr}}
</style></head>
<body><main>
<header><div class="label">GBRC &nbsp; / &nbsp; 미국 시장 연구 &nbsp;·&nbsp; 2026.12.31</div>
<h1>닮은 해의 다음 날은 어땠을까?</h1>
<p>연초부터 전날까지 일간 등락률이 가장 비슷한 3개 연도를 골라, 각각 그다음 거래일의 방향을 한 표씩 셌습니다.</p></header>
<nav aria-label="예측일 선택">
<div class="line"><button id="prev" aria-label="이전 거래일">‹</button><select id="day" aria-label="미국 거래일"></select><button id="next" aria-label="다음 거래일">›</button></div>
<div class="line"><button id="back">12/30 복기</button><button id="live">12/31 사전 기록</button></div>
<label><input type="checkbox" id="hide">실제 결과 가리기</label></nav>
<p id="asof"></p>
<div class="grid" id="cards" aria-live="polite"></div>
<section class="sheet" id="history">
<div class="between"><h2>실제로 맞힌 날</h2><div id="tabs" class="switch" aria-label="집계 기간"></div></div>
<p class="sub" id="dates"></p>
<div class="scores" id="scores" aria-live="polite"></div>
<p id="take" class="summary"></p>
<details class="months"><summary class="extra">7월부터 월별 적중 수 보기</summary><div id="monthly"></div></details>
</section>
<footer>
<details><summary>계산 기준과 한계</summary><p>2016~2025년의 같은 순서 거래일끼리 피어슨 상관계수를 구했습니다. 상관이 0에 가까우면 두 시계열의 동행이 약합니다. 상위 세 해의 순위는 연중 매일 달라질 수 있고, 후보 모두가 올해와 거의 닮지 않아도 세 해가 뽑힙니다. 세 표를 상승 확률로 해석하기 어렵습니다.</p>
<p>비교 항목은 전체 연도 다수결, 등락률에서 전날 등락률을 뺀 값으로 다시 뽑은 세 해, 연말까지 남은 거래일 수를 맞춘 세 해입니다. 보합은 표에서 빼고 동수일 때는 보류합니다. 2023·2025년은 250거래일이라 12/31의 251번째 순서에 쓸 수 없습니다.</p>
<p>미국 정규장 전일 종가 대비 종가, 분할 반영, 현금 분배금 미반영. 비용 0%로 방향만 점검합니다. 12/30까지는 과거 재현이고 12/31은 개장 전에 저장했습니다. 2026년 7~12월 자료는 다른 연구에서도 살펴본 구간입니다.</p></details>
<p>입력 d5bef4239eac &nbsp;·&nbsp; <a href="report.md">상세 보고서</a> &nbsp;·&nbsp; <a href="daily.csv" download>일별 결과 내려받기</a></p></footer>
</main>
<script>
'use strict';
const data=__DATA__;
const $=id=>document.getElementById(id),days=Object.keys(data),symbols=['QQQ','SOXX'];
const dates=days.filter(t=>data[t].QQQ.obs!=null), range=['7월 이후','4분기','11월 이후','12월','최근 20일'];
let period=2;
const md=d=>d.slice(5).replace('-','/'), sign=x=>x>0?'pos':x<0?'neg':'zero';
const arrow=x=>x>0?'↑ 상승':x<0?'↓ 하락':'보류';
const pct=x=>(x>0?'+':'')+x.toFixed(2)+'%';
const label=x=>'<span class="'+sign(x)+'">'+arrow(x)+'</span>';
function analog(rows) {
 return '<table class="analog"><thead><tr><th>과거 거래일</th><th>전날까지 상관</th><th>당일 등락률</th></tr></thead><tbody>'+
 rows.map(([d,c,r])=>{
   const p=Math.min(50,Math.abs(c)*100);
   return '<tr><td>'+d.replaceAll('-','.')+'</td><td><span class="track" aria-hidden="true"><i style="left:'+(c<0?50-p:50)+'%;width:'+p+'%"></i></span>'+c.toFixed(3)+'</td><td class="'+sign(r)+'">'+pct(r)+'</td></tr>'
 }).join('')+'</tbody></table>';
}
function count(rows) {
 const a=rows.filter(q=>q[2]>0).length,b=rows.filter(q=>q[2]<0).length,flat=rows.length-a-b;
 return '상승 '+a+' · 하락 '+b+(flat?' · 보합 '+flat:'');
}
function tile(f,r,hidden) {
 const top=r.ranks.slice(0,3);
 const result=r.obs==null?'미채점':hidden?'결과 숨김':'실제 '+pct(r.pct)+' · '+(r.flag===0||r.obs===0?'미채점':r.flag===r.obs?'적중':'빗나감');
 return '<article class="tile"><div class="between"><h2>'+f+' <span>예상</span></h2><span class="outcome">'+result+'</span></div>'+
 '<div class="vote">'+label(r.flag)+'<small>'+count(top)+'</small></div>'+analog(top)+
 '<details><summary class="extra">나머지 '+(r.ranks.length-3)+'개 연도 보기</summary>'+analog(r.ranks.slice(3))+'</details>'+
 '<dl class="tests"><dt>전체 '+r.ranks.length+'개 연도</dt><dd>'+label(r.all)+'</dd><dt class="sub">'+count(r.ranks)+'</dt><dd></dd>'+
 '<dt>등락률의 전일 대비 변화로 비교</dt><dd>'+label(r.delta)+'</dd><dt>연말까지 남은 일수로 비교</dt><dd>'+label(r.end)+'</dd></dl></article>';
}
function show(t) {
 const i=days.indexOf(t),rec=data[t];
 $('day').value=t;
 $('prev').disabled=i===0;
 $('next').disabled=i===days.length-1;
 $('back').setAttribute('aria-pressed',t==='2026-12-30');$('live').setAttribute('aria-pressed',t==='2026-12-31');
 $('asof').textContent='미국 '+md(t)+' 예상 · '+md(rec.prev)+' 종가까지 사용 · '+(rec.QQQ.obs==null?'개장 전 기록 · 251번째 거래일이 있는 8개 연도만 비교':'과거 재현 · 2016~2025년 비교');
 $('cards').innerHTML=symbols.map(f=>tile(f,rec[f],$('hide').checked)).join('');
 $('history').hidden=$('hide').checked;
}
function totals(f,list) {
 const valid=list.map(d=>data[d][f]).filter(s=>s.flag&&s.obs);
 const pair=valid.filter(s=>s.all);
 const n=valid.length,hit=valid.filter(s=>s.flag===s.obs).length,up=valid.filter(s=>s.obs>0).length;
 return {n,hit,up,rate:(100*hit/n).toFixed(1),common:pair.length,
 a:pair.filter(s=>s.flag===s.obs).length,b:pair.filter(s=>s.all===s.obs).length};
}
function score(f,list) {
 const s=totals(f,list);
 return '<div><div class="between"><h3>'+f+'</h3><span class="rate">'+s.rate+'% <small>'+s.hit+' / '+s.n+'일</small></span></div>'+
 '<div class="meter" aria-hidden="true"><i style="width:'+s.rate+'%"></i><b style="left:'+100*s.up/s.n+'%"></b></div>'+
 '<p>상승 고정 '+s.up+'일 &nbsp;·&nbsp; 하락 고정 '+(s.n-s.up)+'일</p><p class="sub">전체 연도도 방향을 낸 '+s.common+'일 중<br>닮은 3개 연도 '+s.a+'일 적중 &nbsp;·&nbsp; 전체 연도 '+s.b+'일 적중</p></div>';
}
function refresh(p){
 period=p;
 const list=p===4?dates.slice(-20):dates.filter(t=>t.slice(5,7)>=(['07','10','11','12'])[p]);
 $('dates').textContent='2026년 '+md(list[0])+'~'+md(list.at(-1))+' · 위 예측일과 별도 집계 · 막대는 3개 연도 적중률, 세로선은 상승 고정 적중률';
 $('scores').innerHTML=symbols.map(f=>score(f,list)).join('');
 [...$('tabs').children].forEach((el,i)=>el.setAttribute('aria-pressed',p===i));
 $('take').textContent=[
 'QQQ는 절반에 가까웠고, SOXX는 9월 한 달에 21일 중 16일 맞혔습니다. 그달 SOXX가 상승한 날도 16일이었습니다.',
 '4분기 QQQ는 항상 상승과 항상 하락을 모두 앞섰습니다. SOXX는 매일 하락을 예상했을 때 37일로 더 많았습니다.',
 'QQQ는 전체 연도와 예상이 갈린 9일 중 7일을 맞혔지만 전체 연도가 동률이던 5일에는 모두 틀렸습니다. SOXX는 예상이 갈린 12일 중 6일 맞혔습니다.',
 'QQQ는 21일 중 13일 적중했습니다. SOXX는 전체 연도가 동률인 5일을 빼면 두 방식 모두 16일 중 9일 적중했습니다.',
 '직전 20일만 보면 QQQ는 12일, SOXX는 10일 맞혔습니다. 하루의 적중 여부에 따라 적중률이 5%p 바뀌는 작은 표본입니다.'
 ][p];
}
for(const d of days) $('day').add(new Option(d,d));
$('day').onchange=e=>show(e.target.value);$('hide').onchange=()=>show($('day').value);
$('prev').onclick=()=>show(days[$('day').selectedIndex-1]);
$('next').onclick=()=>show(days[$('day').selectedIndex+1]);
$('back').onclick=()=>show('2026-12-30');$('live').onclick=()=>show('2026-12-31');
range.forEach((r,i)=>{const b=document.createElement('button');b.textContent=r;b.onclick=()=>refresh(i);$('tabs').appendChild(b)});
$('monthly').innerHTML='<table><thead><tr><th>월</th><th>QQQ</th><th>QQQ 상승일</th><th>SOXX</th><th>SOXX 상승일</th></tr></thead><tbody>'+
[7,8,9,10,11,12].map(m=>'<tr><td>'+m+'월</td>'+symbols.map(f=>{
 const s=totals(f,dates.filter(t=>Number(t.slice(5,7))===m));return '<td>'+s.hit+'/'+s.n+'</td><td>'+s.up+'일</td>';
}).join('')+'</tr>').join('')+'</tbody></table>';
refresh(period);show('2026-12-30');
</script></body></html>"""


if __name__ == "__main__":
    render()
