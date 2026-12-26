"""Produce one offline, keyboard-accessible comparison from the verified paths."""

import json
from functools import lru_cache
import pandas as pd
import numpy as np
from common37 import (
    HERE,
    TIMES,
    STRESS,
    FIRST,
    LABELS,
    Book,
    average,
    ret,
    focus,
    verify_all,
    carry_focus,
)
from stress37 import calc, get_proof


def series():
    digest = verify_all()
    m = Book()
    proof = get_proof()
    paths = focus() | {"x" + k: v for k, v in carry_focus().items()}
    paper = pd.read_csv(HERE / "paper_daily.csv", index_col=0)
    stress = pd.read_csv(HERE / "stress.csv").set_index(["plan", "method"])
    rolling = pd.read_csv(HERE / "rolling_summary.csv")
    dates = [t[5:].replace("-", "/") for t in m.days if t >= FIRST]
    data = {"dates": dates, "digest": digest, "labels": LABELS, "rows": {}, "rolling": {}}
    keys = {
        "A": "4_25_0_all",
        "B": "4_20_1_all",
        "C": "5_25_0_up1",
        "D": "5_25_0_up08",
        "E": "5_25_0_up08",
    }
    for method in STRESS:

        @lru_cache(None)
        def get(code):
            if code.startswith("paper"):
                tag = code[5:].replace("E", "D")
                x = paper[method + "_" + tag]
            else:
                x = average([calc(m, paths[code], j, method, proof, set()).krw for j in TIMES]).loc[
                    FIRST:
                ]
                np.testing.assert_allclose(
                    ret(x), stress.at[(code, method), "composite"], atol=1e-10, rtol=0
                )
            return [round(v * 100, 9) for v in x]

        data["rows"][method] = {}
        for k, v in keys.items():
            original = get("raw" + k)
            data["rows"][method][k] = [
                (original, get("live")),
                (original, get("moving_reset" if k in "BE" else "reset")),
                (original, get("match" + k)),
                (get("switch" + k), get("reset")),
                (get("xkeep" + v), get("live")),
                (get("paper" + k), get("paper0")),
            ]
        d = {}
        for v in rolling[
            (rolling.method == method) & (rolling.month == "all") & rolling.rule.isin(list("ABCD"))
        ].itertuples():
            d.setdefault(v.horizon, {})[v.rule] = [
                v.wins,
                v.n,
                v.median * 100,
                v.low * 100,
                v.all_delay_wins,
            ]
        data["rolling"][method] = d
    return data


TEMPLATE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>12월의 다섯 경로 · 야간 데스크</title>
<style>
*{box-sizing:border-box}
:root{--ink:#132d3a;--muted:#546b79;--bg:#f1f5f6;--teal:#006c60;--rust:#ae4929;--line:#dce5e9;--pale:#e8f5f1}
body{margin:0;background:var(--bg);color:var(--ink);line-height:1.52;font-family:system-ui,"Malgun Gothic",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1130px;margin:auto;padding:34px 32px 48px}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:24px}
h1,h2,h3,p{margin:0}h1{letter-spacing:-.06em;font-size:clamp(27px,3.7vw,42px);line-height:1.26;margin:6px 0}
h2{font-size:20px;letter-spacing:-.05em}h3{font-size:17px}
.eyebrow{font-size:12px;letter-spacing:.12em;color:var(--teal);font-weight:800}
p,.muted,small,footer{font-size:14px;color:var(--muted)}a{color:var(--teal);text-underline-offset:3px}
header>small{text-align:right}
section{border:1px solid #d9e2e6;border-radius:18px;background:white;padding:26px;margin:16px 0}
.controls{display:grid;grid-template-columns:1.5fr 1fr;gap:18px}
label{display:block;font-size:13px;font-weight:700;color:#3f5764}
select,button,input{font:inherit;cursor:pointer;color:inherit}
select{width:100%;background:#fff;border:1px solid #adbec5;border-radius:9px;min-height:44px;padding:8px 10px;display:block;font-size:15px;margin-top:6px;color:var(--ink)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #c97020;outline-offset:2px}
.memo{margin:15px 0 22px;min-height:25px}
.split{display:grid;grid-template-columns:1.12fr 1fr;gap:26px}
.split>div{min-width:0}
.score{display:flex;gap:10px;align-items:center;flex-wrap:wrap;border-top:1px solid var(--line);padding-top:18px;font-weight:bold;letter-spacing:-.03em}
#score{font-size:26px;color:var(--teal)}
.rows,.row{display:grid;grid-template-columns:minmax(160px,2.35fr) repeat(3,minmax(61px,1fr));gap:5px;align-items:center;text-align:right;width:100%;padding:12px 10px}
.rows{font-size:12px;color:var(--muted);border-bottom:1px solid var(--line);font-weight:650}
.rows span:first-child{text-align:left}
.row{background:#fff;border:1px solid transparent;border-bottom-color:#e4eaec;border-radius:0;font-size:14px}
.row[aria-pressed=true]{background:var(--pale);border-radius:9px;border-color:#7ab9aa}
.row:hover{background:#f1f8f7}
.name{display:flex;align-items:center;gap:9px;text-align:left;letter-spacing:-.025em;font-size:14px;line-height:1.4}
.name b{display:grid;place-content:center;width:27px;height:29px;flex-shrink:0;border:1px solid var(--line);border-radius:6px;font-size:14px}
.row[aria-pressed=true] .name b{background:var(--teal);color:white;border-color:var(--teal)}
.pos{color:var(--teal)}.neg{color:var(--rust)}.neutral{color:var(--muted)}
.chart{background:#f7fafb;padding:16px;border-radius:12px}
.legend{font-size:13px;color:var(--muted);display:flex;gap:14px;flex-wrap:wrap;margin-top:6px}
.legend span:before{content:"";width:17px;display:inline-block;vertical-align:middle;margin-right:6px;border-top:3px solid var(--teal)}
.legend .ref:before{border-top:2px dashed #728596}
svg{display:block;width:100%;height:auto;overflow:visible;margin-top:8px}
input{width:100%;accent-color:var(--teal);margin:0}
.output{font-size:13px;color:#455d68;min-height:27px;margin-top:4px;display:flex;justify-content:space-between;gap:4px;flex-wrap:wrap}
.output strong{font-weight:740}
.footnote{margin-top:14px;font-size:13px}
.result-note{border-top:1px solid #dbe6e9;margin-top:8px;padding-top:10px;line-height:1.65;font-size:13px}
.banner{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;flex-wrap:wrap}
.banner select{margin:0;min-height:36px;max-width:170px;width:auto;font-size:14px}
table{width:100%;border-collapse:collapse;text-align:right;margin-top:16px;font-size:14px}
td,th{padding:10px 6px;border-bottom:1px solid var(--line)}
th{font-size:13px;font-weight:650;color:var(--muted)}th:first-child,td:first-child{text-align:left}
footer{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:0 4px;font-size:12px}
@media(max-width:970px){.split{grid-template-columns:1fr}.chart{display:grid;grid-template-columns:1fr 1fr;gap:5px}.chart svg,.chart input,.chart .output,.result-note{grid-column:1/-1}svg{max-width:600px;margin:auto}.legend{justify-self:end}}
@media(max-width:680px){main{padding:19px 10px 30px}header{display:block;padding:0 6px;margin:0}header>small{display:block;text-align:left;font-size:12px;margin-top:8px}section{padding:15px 11px;border-radius:13px}.controls{grid-template-columns:1fr;gap:10px}.memo{font-size:13px;margin:11px 0 15px}.row,.rows{grid-template-columns:minmax(90px,1.65fr) repeat(3,minmax(49px,1fr));padding:12px 3px;gap:2px;font-size:12px}.name{gap:5px;font-size:12px}.name b{width:20px;height:24px}.score{font-size:14px}.chart{display:block;padding:12px}.legend{justify-self:start}.output{font-size:12px}td,th{font-size:12px;padding:9px 3px}.banner h2{font-size:18px}.banner select{font-size:13px}h3{font-size:16px}}
@media print{body{background:white}main{padding:0}section{break-inside:avoid;margin:6px 0}input{display:none}}
</style>
</head>
<body><main>
<header><div><div class="eyebrow">GBRC　/　야간 데스크　·　연구 37</div>
<h1>12월의 다섯 경로</h1><p>같은 규칙도 출발할 때 가진 종목과 평단에 따라 결과가 달라집니다.</p></div>
<small>미국 2026년 12월 24일 마감<br>원화 복리　·　추가 비용 0%　·　모의 비교</small></header>
<section>
<div class="controls">
<label>출발 조건과 비교 기준<select id="basis">
<option>원래 선발 경로와 연속 운용 현행</option>
<option>원래 선발 경로와 같은 날 재선정한 현행</option>
<option>경로별 11월 말 잔고를 공유하고 재선정</option>
<option>모두 11월 말 현행 잔고에서 재선정</option>
<option>현행 잔고에서 적격 종목을 남기고 전환</option>
<option>12월 14일 이후 모의 원장에 차이 반영</option>
</select></label>
<label>익절 체결 가정<select id="method">
<option value="usual">1센트 돌파 시 지정가</option>
<option value="first">첫 돌파 분 매수호가 확인</option>
<option value="retry">재돌파 분까지 매수호가 확인</option>
<option value="better">재돌파 확인과 활성 직후 가격 개선</option>
</select></label></div>
<p class="memo" id="memo"></p>
<div class="split"><div>
<div class="score" aria-live="polite"><span id="score"></span><span id="winner"></span></div>
<div class="rows"><span>경로 선택</span><span>수익률</span><span>현행</span><span>차이</span></div>
<div id="rows"></div>
<p class="footnote">차이 단위는 %p이며 반올림 전에 계산했습니다. D와 E는 12월 규칙이 같습니다. 상승 여부는 각 종목의 전일 종가로 판단합니다.</p>
</div>
<div class="chart"><h3 id="lineTitle"></h3>
<div class="legend"><span id="candidate"></span><span class="ref">비교 현행</span></div>
<svg id="curve" viewBox="0 0 410 200" role="img" aria-label="선택한 경로와 현행의 누적 수익률"></svg>
<input id="cursor" type="range" min="0" max="18" aria-label="누적 수익률을 볼 날짜">
<div class="output" id="readout" aria-live="polite"></div>
<p class="result-note" id="story"></p>
</div></div>
</section>
<section>
<div class="banner"><h2>바꾸는 날짜가 달랐다면</h2><select id="horizon" aria-label="전환 뒤 평가 기간"><option value="10d">다음 10거래일</option><option value="5d">다음 5거래일</option><option value="to_end">12월 24일까지</option></select></div>
<p id="subtitle"></p>
<table><thead><tr><th>규칙</th><th>합산 우세</th><th>차이 중앙값</th><th>최악 차이</th><th>세 시각 모두 우세</th></tr></thead><tbody id="windows"></tbody></table>
<p class="footnote">매번 전환 직전까지 현행을 유지하고 적격 종목과 평단을 이어 갑니다. 전환일을 포함하며, 12월 24일까지 비교할 때는 5거래일 이상 남은 경우만 집계했습니다. 구간끼리 겹치므로 우세 횟수를 독립된 성공 확률로 해석할 수 없습니다.</p>
</section>
<footer><span>모의 원장은 시가 교체를 쓰며 나머지는 개장 1·5·15분 호가로 계산한 세 경로를 합쳤습니다.</span><span id="hash"></span></footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id)
const captions=[
"12월 1~24일입니다. 각 선발 경로의 11월 말 잔고를 이어 가며, 비교 현행은 명단을 강제로 초기화하지 않습니다.",
"직전 검증에서 다섯 경로가 앞선 기준입니다. B·E의 비교 현행은 9월부터 월초마다, A·C·D는 12월 1일에만 명단을 새로 뽑습니다.",
"각 경로가 들고 온 11월 말 잔고에서 양쪽 모두 12월 1일에 명단을 새로 뽑습니다. 경로마다 비교 현행이 다를 수 있습니다.",
"11월 말까지 모두 현행으로 운용한 뒤 양쪽 모두 12월 1일에 명단을 새로 뽑습니다. D와 E가 같은 결과를 냅니다.",
"11월 말까지 모두 현행으로 운용합니다. 12월 1일에 기존 적격 종목을 먼저 남긴 뒤 빈자리만 채웁니다. D와 E는 같습니다.",
"12월 14~24일 9거래일만 봅니다. 당시 모의 원장에 시가 교체 방식의 달러 수익 차이를 반영했습니다. 기본 가정의 현행만 당시 기록입니다."
]
const notes={A:"11월 선발 · 동일비중 4종목, 25위 안이면 유지",B:"직전 두 달 선발 · 4종목, 20위 유지, 익절 뒤 명단에서 빠질 때까지 재편입 제한",C:"7~11월 선발 · 전일 상승 시 익절 해제, 그 외 변동성 1배",D:"11월 선발 · 전일 상승 시 익절 해제, 그 외 변동성 0.8배",E:"직전 두 달 선발 · 12월은 D와 같은 익절 규칙"}
let current="A", candidates={}
const format=(n,u="%")=>(n>.00000001?"+":n<-.00000001?"−":"")+Math.abs(n).toFixed(2)+u
const cls=n=>n>1e-8?"pos":n< -1e-8?"neg":"neutral"
const cum=v=>{const out=[0];for(const r of v)out.push((1+out.at(-1)/100)*(100+r)-100);return out}
function render(){
 const mode=$("basis").selectedIndex, method=$("method").value
 $("memo").textContent=captions[mode]
 $("rows").replaceChildren()
 let wins=0
 for (let k of "ABCDE"){
  let [r,s]=data.rows[method][k][mode], a=cum(r), b=cum(s), x=a.at(-1), y=b.at(-1), gap=x-y
  if(gap>1e-8)wins++
  candidates[k]={a,b,r,s}
  const btn=document.createElement("button")
  btn.className="row"
  btn.setAttribute("aria-label",k+" "+data.labels[k]+" 상세 보기")
  btn.dataset.key=k
  btn.innerHTML='<span class="name"><b>'+k+'</b><span>'+data.labels[k]+'</span></span><span>'+format(x)+'</span><span>'+format(y)+'</span><strong class="'+cls(gap)+'">'+format(gap,"")+'</strong>'
  btn.addEventListener("click",()=>choose(k))
  $("rows").append(btn)
 }
 $("score").textContent=wins+" / 5"
 $("winner").textContent=(mode===5?"도입 후 9일":"12월 18거래일")+" 동안 현행보다 높은 경로"
 choose(current)
 roll()
}
function choose(k){
 current=k
 for(const btn of document.querySelectorAll(".row"))btn.setAttribute("aria-pressed",btn.dataset.key===k)
 let {a,b,r,s}=candidates[k], best=0
 const diff=r.map((v,i)=>Math.log1p(v/100)-Math.log1p(s[i]/100))
 best=diff.indexOf(Math.max(...diff))
 const ex=v=>cum(v.filter((_,i)=>i!==best)).at(-1)
 const z=ex(r)-ex(s)
 $("story").innerHTML=notes[k]+"<br>가장 유리했던 "+data.dates.slice(-r.length)[best]+" 수익을 빼면 차이는 <b class='"+cls(z)+"'>"+format(z,"%p")+"</b>입니다."
 $("lineTitle").textContent=k+" 경로의 누적 수익률"
 $("candidate").textContent=k+" 경로"
 $("cursor").max=r.length
 $("cursor").value=r.length
 plot()
}
function plot(){
 const {a,b,r}=candidates[current],len=r.length, pos=Number($("cursor").value)
 const dates=["시작",...data.dates.slice(-len)]
 const top=Math.ceil(Math.max(...a,...b,1)), bottom=Math.floor(Math.min(...a,...b,0))
 const x=i=>42+346*i/len, y=n=>12+(top-n)*152/(top-bottom)
 const point=(arr,c,d)=>'<polyline stroke="'+c+'" stroke-width="2.5" fill="none" stroke-dasharray="'+d+'" stroke-linejoin="round" points="'+arr.map((v,i)=>x(i)+","+y(v)).join(" ")+'"/><circle cx="'+x(pos)+'" cy="'+y(arr[pos])+'" r="4.5" fill="'+c+'" stroke="white" stroke-width="1.6"/>'
 let h=""
 for(let t=top;t>=bottom;t-=1){
    if(t%2!==0 && top-bottom>8 && t!==top)continue
    h+='<path d="M42 '+y(t)+' H388" stroke="'+(t?"#d7e0e5":"#9eafb8")+'"/><text x="34" y="'+(y(t)+4)+'" text-anchor="end" font-size="12" fill="#526878">'+t+'%</text>'
 }
 for(let i of [0,Math.round(len/4),Math.round(len/2),Math.round(3*len/4),len]){
    h+='<text x="'+x(i)+'" y="187" text-anchor="middle" font-size="12" fill="#526878">'+dates[i]+'</text>'
 }
 h+='<path d="M'+x(pos)+' 12 V164" stroke="#7c969f" stroke-dasharray="3 4"/>'
 $("curve").innerHTML=h+point(b,"#728596","5 4")+point(a,"#006c60","none")
 $("cursor").setAttribute("aria-valuetext",dates[pos])
 $("readout").innerHTML="<strong>"+dates[pos]+"</strong><span>"+current+" "+format(a[pos])+"　현행 "+format(b[pos])+"</span><strong class='"+cls(a[pos]-b[pos])+"'>"+format(a[pos]-b[pos],"%p")+"</strong>"
}
function roll(){
 const rows=data.rolling[$("method").value][$("horizon").value]
 $("subtitle").textContent="11월 2일 이후 적격 종목을 유지한 전환을 비교합니다. 위 표와 별도로 익절 가정만 공유하며 D와 E는 한 번만 셉니다."
 $("windows").innerHTML=Object.entries(rows).map(([k,[w,n,mid,low,all]])=>'<tr><td><b>'+k+'</b></td><td>'+w+' / '+n+'</td><td class="'+cls(mid)+'">'+format(mid,"%p")+'</td><td class="'+cls(low)+'">'+format(low,"%p")+'</td><td>'+all+' / '+n+'</td></tr>').join("")
}
$("basis").onchange=render
$("method").onchange=render
$("horizon").onchange=roll
$("cursor").oninput=plot
$("hash").textContent="입력 "+data.digest
render()
</script></body></html>"""


if __name__ == "__main__":
    payload = json.dumps(series(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (HERE / "compare.html").write_text(
        TEMPLATE.replace("__DATA__", payload) + "\n", encoding="utf8", newline="\n"
    )
