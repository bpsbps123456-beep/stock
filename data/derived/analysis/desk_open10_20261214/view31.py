"""Self-contained interactive comparison. Reconstruct every curve from the daily ledgers."""

from __future__ import annotations

import json
import numpy as np

from signals31 import run, read, seal
import discount31 as extra

FIELDS = [
    "ret",
    "dd",
    "exposure",
    "fill_cash",
    "spent",
    "exits",
    "trades",
    "usd",
    "fee10",
    "fee25",
    "low",
    "worst",
    "waits",
    "bought",
    "fill_rate",
]
DATES = {
    "Nov+": ("2026-11-02", "2026-12-11"),
    "Nov": ("2026-11-02", "2026-11-30"),
    "Dec": ("2026-12-01", "2026-12-11"),
    "Q4": ("2026-10-01", "2026-12-11"),
    "Q3": ("2026-07-01", "2026-09-30"),
    "H2": ("2026-07-01", "2026-12-11"),
}


def build(root):
    d = read("history")
    grid = read("grid")
    values, changes, dates = {}, {}, {}
    assert len(grid) == 3672
    assert d.shape[0] == 153 * 2 * (115 + 29 + 29)
    for (mode, case), rows in d.groupby(["mode", "case"]):
        key = mode + "." + case
        days = dates[key] = sorted(rows.day.unique())
        assert len(days) == (115 if case == "carry" else 29)
        by = changes[key] = {}
        for name, part in rows.groupby("name"):
            assert list(part.day) == days
            mat = part[["r1", "r2", "r3"]].to_numpy()
            by[name] = np.rint(mat * 1e10).astype(int).ravel().tolist()
    for r in grid.itertuples():
        key = r.mode + "." + r.case
        lo, hi = DATES[r.period]
        days = dates[key]
        z = np.array(changes[key][r.name]).reshape(-1, 3) / 1e10
        nav = (1 + z[days.index(lo) : days.index(hi) + 1]).cumprod(axis=0)
        draw = nav / np.maximum(1.0, np.maximum.accumulate(nav, axis=0)) - 1
        assert abs(nav[-1].mean() - 1 - r.ret) < 1e-8
        assert abs(draw.min(axis=0).mean() - r.dd) < 1e-8
        values.setdefault(key + "." + r.period, {})[r.name] = [
            round(float(getattr(r, k)), 8) for k in FIELDS
        ]
    assert extra.fast.lock() == "8b9c01a44111" and extra.lock() == "b9a45351704f"
    speed = {}
    for t in read("speed").query("delay==0 and name!='now'").itertuples():
        key = ".".join([t.mode, t.case, t.period])
        speed.setdefault(key, {})[t.name] = [t.ret, t.dd, t.bought, t.above]
    for t in read("discount").itertuples():
        key = ".".join([t.mode, t.case, t.period])
        speed[key][t.name].extend([t.ret, t.dd, t.bought])
    assert len(speed) == len(values) and all(len(x) == 6 for x in speed.values())
    assert all(len(row) == 7 for x in speed.values() for row in x.values())
    content = dict(fields=FIELDS, values=values, days=dates, history=changes, intervals=DATES, speed=speed)
    data = json.dumps(content, allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("__DIGEST__", seal()).replace("__DATA__", data)
    (root / "compare.html").write_bytes(page.encode("utf8"))
    print("Chart parity checked", len(grid), flush=True)


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>개장 10분 하락 매수 비교 · GBRC</title>
<style>
*{box-sizing:border-box}body{--ink:#192f3a;--dim:#526670;--rule:#d9e2e5;--deep:#0f4950;--teal:#007363;margin:0;background:#f2f5f5;color:var(--ink);font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
main{max-width:1140px;margin:0 auto;padding:27px 24px 40px}header{display:flex;align-items:center;justify-content:space-between;gap:1em}
mark{background:#d9eee7;color:#0b5747;border-radius:5px;padding:5px 10px;font-weight:700;font-size:13px}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3.3vw,38px);letter-spacing:-.045em;line-height:1.27;margin:18px 0 10px}h2{font-size:18px;letter-spacing:-.035em}
small,.note,footer,.eyebrow{font-size:13px;color:var(--dim)}.eyebrow{letter-spacing:.12em;font-weight:700}
strong{font-weight:720}section{margin-top:15px;background:white;border:1px solid var(--rule);border-radius:15px;padding:19px}
.filters{display:grid;grid-template-columns:repeat(3,1fr);gap:12px 16px}select,button{font:inherit;color:var(--ink);cursor:pointer}select{display:block;width:100%;border:1px solid #b9c9cf;border-radius:7px;background:#fff;padding:9px 8px;font-size:15px;font-weight:600;min-height:43px;margin-top:4px}
label{font-size:13px;color:var(--dim);font-weight:600;min-width:0}button{border:1px solid var(--rule);border-radius:7px;background:white;padding:7px 12px;font-size:14px;font-weight:600}button:hover{background:#e4f4ee}button:focus-visible,select:focus-visible{outline:3px solid #c8811a;outline-offset:2px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:15px}
.metric{background:white;border:1px solid var(--rule);border-radius:13px;padding:15px 17px}.metric strong{display:block;font-size:clamp(23px,2.65vw,32px);letter-spacing:-.04em;line-height:1.25;margin:4px 0 6px}.metric:first-child{background:var(--deep);color:white}.metric:first-child small{color:#d2f2e7}
.mainline{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px}
#legend{display:flex;gap:15px;flex-wrap:wrap;font-size:13px;margin:12px 0 0}
#legend span{display:flex;gap:6px;align-items:center}i{width:17px;height:3px;display:inline-block;background:var(--c)}
#plot{width:100%;display:block;overflow:visible;touch-action:pan-y;outline-offset:4px}
#tip{padding:9px 10px;background:#eef4f4;min-height:40px;border-radius:6px;display:flex;flex-wrap:wrap;gap:0 16px;font-size:13px}
.scroller{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}th,td{text-align:right;padding:10px 11px;border-bottom:1px solid #e2e8eb}th{color:var(--dim);font-size:13px;background:#f7f9fa}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}td button{padding:4px 8px;color:var(--teal);font-weight:650}
tr.sel{background:#e3f3ee;font-weight:700}section .note{margin:9px 0 0}
details{margin:16px 0;background:white;border:1px solid var(--rule);border-radius:12px;padding:15px 18px}summary{cursor:pointer;font-weight:bold}li{margin-top:5px}ul{padding-left:18px}footer{line-height:1.75}a{color:var(--teal)}
@media(max-width:755px){main{padding:18px 12px}.filters,.metrics{grid-template-columns:1fr 1fr;gap:9px}.metric{padding:12px}section{padding:13px}select{font-size:14px;padding:8px 3px}.note,small{font-size:12px}h2{font-size:17px}th,td{padding:9px 8px}td:first-child,th:first-child{position:sticky;left:0;background:white}tr.sel td:first-child{background:#e3f3ee}header .eyebrow{font-size:11px}#legend{gap:5px 10px}}
@media(max-width:380px){.metric{padding:10px 8px}.metric strong{font-size:21px}.filters{grid-template-columns:1fr}}
</style>
</head><body>
<main>
<header><span class="eyebrow">GBRC · 2026.12.14</span><mark>과거 모의 비교 · 주문 연결 없음</mark></header>
<h1>첫 10분, 하락을 기다리면 나을까?</h1>
<p>명단 교체일에 늘릴 금액 중 일부만 기다립니다. 09:40까지 조건을 충족하지 못하면 그 돈은 다음 교체까지 달러 현금으로 남습니다.</p>
<section>
<div class="mainline"><h2>비교 조건</h2><button id="reset">처음 조건으로</button></div>
<div class="filters">
<label>계좌 출발<select id="account"><option value="fresh">11/2 현금 출발</option><option value="switch">11/2부터 진입만 변경</option><option value="carry">7월부터 각자 운용</option></select></label>
<label>성과 기간<select id="period"><option value="Nov+">11/2~12/11</option><option value="Nov">11월</option><option value="Dec">12/1~12/11</option><option value="Q4">4분기 누적</option><option value="Q3">3분기</option><option value="H2">7/1~12/11</option></select></label>
<label>즉시 거래 기준<select id="mode"><option value="open">데스크 시가</option><option value="manual">개장 1~3분 후 호가</option></select></label>
<label>하락 기준점<select id="anchor"><option value="O">정규장 첫 체결가</option><option value="C">전일 종가</option><option value="H">직전까지 최고 매수호가</option></select></label>
<label>필요한 하락 폭<select id="cut"></select></label>
<label>대기할 금액 비율<select id="weight"><option>25</option><option selected>50</option><option>75</option><option>100</option></select></label>
</div>
<p id="explain" class="note"></p></section>
<div id="stats" class="metrics" aria-live="polite"></div>
<section>
<div class="mainline"><h2>원화 누적수익률</h2><small id="span"></small></div>
<div id="legend"></div>
<svg id="plot" tabindex="0" role="img" aria-label="거래일별 수익률. 좌우 방향키로 날짜 이동"></svg>
<div id="tip"></div>
<p class="note">그래프에서 날짜를 누르거나 방향키로 이동하세요. 세 시점에 각각 같은 원금으로 시작한 계좌의 평균입니다. 최대낙폭도 각 계좌에서 먼저 계산한 뒤 평균합니다.</p>
</section>
<section>
<div class="mainline"><h2>대기 비율과 대조군</h2><small>버튼을 눌러 비율 변경</small></div>
<div id="allocation" class="scroller"></div>
<p class="note">매수액 비율은 매번 계획한 증액 대비 실제 투입액입니다. 10분 뒤 매수와 현금 유지는 같은 금액을 따로 두었을 때의 대조군입니다.</p>
</section>
<section>
<div class="mainline"><h2>하락 폭별 결과</h2><small id="sweep"></small></div>
<div id="levels" class="scroller"></div>
<p class="note">거래비용 본값은 0%입니다. 비용 열은 매수·매도 각각에 가상 비용을 적용한 수익률입니다. 세 시각 중 낮은 수익률도 함께 표시합니다.</p>
</section>
<section>
<div class="mainline"><h2>직전 60초 안에 급락했을 때</h2><mark>추가 확인 12개</mark></div>
<p class="note">위에서 고른 계좌·기간·즉시 거래 기준을 적용합니다. 개장 후 10분 동안 매 순간 직전 60초의 가장 높은 매수호가에서 하락 폭을 잽니다. 개장 후 60초 전에는 정규장 첫 거래부터 계산합니다.</p>
<div id="burst" class="scroller"></div>
<p class="note">급락 직전에 이미 많이 올랐다면 급락해도 비쌀 수 있습니다. 오른쪽 세 열은 시가와 즉시 매수가보다도 같은 폭만큼 낮아야 한다는 조건을 더했습니다. 체결 건수는 세 시점의 평균입니다. 모두 첫 비교 결과를 본 뒤 추가한 확인용 조건입니다.</p>
</section>
<details><summary>체결 가정과 읽는 법</summary>
<ul><li>SOXX가 전일 100일선 미만인 방어 구간에서 결합 5개를 매일 점검합니다. 명단이 그대로면 대기분을 보충하지 않습니다. 100일선 이상인 날의 TIME 규칙은 그대로입니다.</li>
<li>데스크 시가 모형은 정규장 첫 체결 5·15·30초 후, 호가 모형은 개장 후 1·2·3분 시점의 거래가 끝난 뒤부터 기다립니다. 지연 개장일에는 첫 분봉을 확인할 때까지 호가 거래도 미룹니다.</li>
<li>매도호가가 매수 지정가보다 1센트 이상 낮을 때 지정가에 체결된 것으로 계산합니다. 시간 외 거래는 제외합니다. 직전까지의 고점이나 전일 종가 기준이면 시가보다 비싸게 살 수도 있습니다.</li>
<li>변동성은 직전 거래일까지 일별 수익률 20개의 표본표준편차입니다. 익절 목표율은 변동성 1배를 1~12%로 제한한 값이며, 매수 뒤 새 평단에 적용합니다. 09:45 이후 1분봉 고가가 지정가보다 1센트 이상 높을 때 전량 익절합니다.</li>
<li>투입하지 않은 달러의 환율 변동은 포함합니다. 세금·이자·시장 충격·잔량 부족은 반영하지 않습니다. 기본 153개와 추가 12개를 같은 자료로 비교했으므로 화면에서 고른 최고값은 앞으로의 수익을 보장하지 않습니다.</li></ul>
</details>
<footer>GBRC · 미국 동부 시각 기준 · 입력 __DIGEST__ · 8b9c01a44111 · b9a45351704f · <a href="report.md">연구 보고서</a> · <a href="grid.csv">전체 결과 CSV</a></footer>
</main>
<script>
"use strict";
const data=__DATA__;
const $=id=>document.getElementById(id), val=id=>$(id).value;
const pct=(x,sign=true,d=2)=> (x>0.0000001&&sign?"+":"")+(100*x).toFixed(d)+"%";
const points=x=>pct(x)+"p", rate=x=>pct(x,false,1), count=x=>Number(x.toFixed(1)).toLocaleString('ko-KR');
const colors=["#007363","#2f486b","#bd591c","#82748f"];
const limits=[50,100,150,200,250,300].map(n=>["p"+n,(n/100).toFixed(1)+"%"]).concat([15,25,35,50,75,100].map(n=>["v"+n,"변동성 "+(n/100).toFixed(2)+"배"]));
const labels=Object.fromEntries(limits);
$("cut").innerHTML=limits.map(([v,n])=>'<option value="'+v+'">'+n+'</option>').join("");
for(const n of $("weight").options){const v=n.value;n.value=v;n.textContent=v+"%"}
let dates=[],lines=[],active=0,records={},current;
function row(id){const a=records[id];return Object.fromEntries(data.fields.map((name,i)=>[name,a[i]]))}
function chart(series){
  const dateList=data.days[current],bounds=data.intervals[val("period")];
  const begin=dateList.indexOf(bounds[0]),end=dateList.indexOf(bounds[1])+1;
  dates=["출발",...dateList.slice(begin,end).map(v=>v.slice(5).replace("-","/"))];
  lines=series.map(([id,label],i)=>{
    const vec=[1,1,1],curve=[0],r=data.history[current][id];
    for(let j=begin;j<end;j++){
      for(let k=0;k<3;k++)vec[k]*=1+r[3*j+k]/1e10;
      curve.push((vec[0]+vec[1]+vec[2])/3-1);
    }
    return {id,label,curve,color:colors[i]};
  });
  $("legend").innerHTML=lines.map(l=>'<span><i style="--c:'+l.color+'"></i>'+l.label+' <b>'+pct(l.curve.at(-1))+'</b></span>').join("");
  $("span").textContent=bounds[0]+" ~ "+bounds[1]+" · "+(end-begin)+"거래일";
  active=dates.length-1;
  draw();
}
function draw(){
  if(!dates.length)return;
  const svg=$("plot"),w=svg.clientWidth||840,h=w<510?232:284;
  const pad=48,last=dates.length-1,width=w-pad-14;
  const all=lines.flatMap(l=>l.curve),min=Math.min(...all),max=Math.max(...all);
  const step=[.005,.01,.02,.025,.05,.1,.15,.2,.3,.4,.5].find(s=>(max-min)<=s*5)||1;
  const top=Math.ceil(max/step)*step,btm=Math.floor(min/step)*step;
  const x=j=>pad+width*j/last, y=r=>18+(h-51)*(top-r)/(top-btm||1);
  let chart="";
  for(let v=btm;v<=top+1e-9;v+=step){
    const tick=Number((100*v).toFixed(1));
    chart+='<line x1="'+pad+'" x2="'+(w-9)+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="'+(tick===0?"#9cb0bb":"#e2eaed")+'"/><text x="'+(pad-7)+'" y="'+(y(v)+4)+'" text-anchor="end">'+tick+'%</text>';
  }
  const ticks=Math.min(last,Math.max(3,Math.floor(width/85)));
  for(let j=0;j<=ticks;j++){
    const k=Math.round(last*j/ticks);
    chart+='<text x="'+x(k)+'" y="'+(h-9)+'" text-anchor="'+(j===ticks?"end":"middle")+'">'+dates[k]+'</text>';
  }
  lines.forEach(({curve,color},index)=>{
    const points=curve.map((r,j)=>x(j).toFixed(1)+','+y(r).toFixed(2)).join(" ");
    chart+='<polyline fill="none" stroke-linejoin="round" stroke="'+color+'" stroke-width="'+(index===0?3:2)+'" stroke-dasharray="'+(index<2?"none":index===2?"6,4":"2,4")+'" points="'+points+'"/>';
  });
  svg.setAttribute("height",h);svg.setAttribute("viewBox","0 0 "+w+" "+h);
  svg.innerHTML='<g font-family="system-ui,sans-serif" font-size="11" fill="#526670">'+chart+'</g><g id="marker"></g>';
  function mark(j){
    j=Math.max(0,Math.min(j,last));active=j;
    $("marker").innerHTML='<line x1="'+x(j)+'" x2="'+x(j)+'" y1="10" y2="'+(h-30)+'" stroke="#7e949d" stroke-dasharray="3,3"/>'+lines.map(l=>'<circle cx="'+x(j)+'" cy="'+y(l.curve[j])+'" r="4" fill="'+l.color+'" stroke="white" stroke-width="1.5"/>').join("");
    $("tip").innerHTML="<strong>"+dates[j]+"</strong>"+lines.map(l=>'<span>'+l.label+' '+pct(l.curve[j])+'</span>').join("");
  }
  svg.onpointermove=svg.onpointerdown=e=>mark(Math.round((e.clientX-svg.getBoundingClientRect().left-pad)*last/width));
  svg.onkeydown=e=>{if(["ArrowRight","ArrowLeft"].includes(e.key)){e.preventDefault();mark(active+(e.key==="ArrowRight"?1:-1))}};
  mark(active);
}
function table(id,titles,items){
  $(id).innerHTML='<table><thead><tr>'+titles.map(t=>'<th scope="col">'+t+'</th>').join("")+'</tr></thead><tbody>'+items.map(([on,...cells])=>'<tr class="'+(on?"sel":"")+'">'+cells.map(c=>'<td>'+c+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
}
const button=(field,key,title)=>'<button data-target="'+field+'" data-param="'+key+'">'+title+'</button>';
function render(){
  const ca=val("account"),mode=val("mode");
  for(const o of $("period").options)o.disabled=ca!=="carry"&&["H2","Q3","Q4"].includes(o.value);
  if($("period").selectedOptions[0].disabled)$("period").value="Nov+";
  const a=val("anchor"),q=val("cut"),w=val("weight"),name=a+q+"_"+w;
  current=mode+"."+ca;
  records=data.values[current+"."+val("period")];
  const base=row("now"),r=row(name),cash="cash_"+w,time="time_"+w;
  const metric=(t,n,d)=>'<div class="metric"><small>'+t+'</small><strong>'+n+'</strong><small>'+d+'</small></div>';
  $("explain").textContent=(ca==="fresh"?"11월 2일에 달러 현금에서 출발합니다.":ca==="carry"?"7월에 운용을 시작해 직전 보유와 평단을 이어 갑니다.":"10월까지 즉시 매수한 같은 계좌에서 출발합니다.")+" "+(mode==="open"?"정규장 첫 체결 후 5·15·30초부터 대기합니다.":"1·2·3분 시점에 호가로 거래한 뒤 대기합니다.")+" 방어일 매수 증액의 "+(100-w)+"%는 즉시, "+w+"%는 조건부입니다.";
  $("stats").innerHTML=metric("원화 누적수익",pct(r.ret),"즉시 대비 "+points(r.ret-base.ret))+
   metric("최대낙폭",pct(r.dd),"즉시 매수 "+pct(base.dd))+
   metric("대기금 체결률",rate(r.fill_cash),"건수 기준 "+rate(r.fill_rate))+
   metric("종가 평균 주식 비중",rate(r.exposure),"즉시 매수 "+rate(base.exposure));
  chart([[name,"하락 대기"],["now","즉시 매수"],[time,"10분 후"],[cash,"현금 유지"]]);
  const sp=data.speed[current+"."+val("period")];
  table("burst",["60초 하락 · 대기 비율","수익","즉시 대비","낙폭","체결 건수","그중 더 비쌈","할인 조건 추가","낙폭","체결 건수"],
    Object.entries(sp).map(([id,arr])=>{
      const [code,n]=id.split("_"),[r,d,k,u,v,d2,k2]=arr;
      return [id===name,(code==="Hp100"?"1%":"변동성 0.5배")+" · "+n+"%",pct(r),points(r-base.ret),pct(d),count(k),count(u),pct(v),pct(d2),count(k2)];
    }));
  const opts=[["now","전액 즉시"],...[25,50,75,100].map(n=>[a+q+"_"+n,button("weight",n,n+"% 대기")]),[time,w+"% 10분 후"],[cash,w+"% 현금"]];
  table("allocation",["비교 방식","원화 수익","즉시 대비","최대낙폭","매수액 비율","주식 비중","익절 건수","달러 수익"],
    opts.map(([id,label])=>{const v=row(id);return [id===name,label,pct(v.ret),id==="now"?"기준":points(v.ret-base.ret),pct(v.dd),rate(v.spent),rate(v.exposure),count(v.exits),pct(v.usd)]}));
  $("sweep").textContent=$("anchor").selectedOptions[0].textContent+" 기준 · "+w+"% 대기";
  table("levels",["하락 폭","원화 수익","즉시 대비","최대낙폭","대기금 체결률","시각별 최저","비용 0.1%","비용 0.25%"],
   limits.map(([key,title])=>{const id=a+key+"_"+w,v=row(id);return [id===name,button("cut",key,title),pct(v.ret),points(v.ret-base.ret),pct(v.dd),rate(v.fill_cash),pct(v.low),pct(v.fee10),pct(v.fee25)]}));
}
function reset(){
  for(const [key,value] of Object.entries({account:"fresh",period:"Nov+",mode:"open",anchor:"O",cut:"p100",weight:"50"}))$(key).value=value;
  render();
}
document.addEventListener("change",render);
document.addEventListener("click",event=>{
  const target=event.target.dataset.target;
  if(target){$(target).value=event.target.dataset.param;render()}
});
$("reset").onclick=reset;
window.addEventListener("resize",draw);
reset();
</script></body></html>
"""


if __name__ == "__main__":
    run(build)
