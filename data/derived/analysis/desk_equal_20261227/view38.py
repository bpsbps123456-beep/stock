"""Create a self-contained offline comparison with no external fonts or data requests."""

import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("five", "four", "base", "drop5_25", "drop1_25")


def rows(name):
    with (HERE / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def build():
    daily = defaultdict(lambda: defaultdict(dict))
    stock = defaultdict(list)
    for r in rows("calendar"):
        if r["rule"] in KEYS:
            tag = r["mode"] + "_" + r["scope"]
            daily[tag][r["day"]][r["rule"]] = r
    # Only the first-place exclusion changes. Preserve the original CSV as a research record.
    for r in rows("decision/chart"):
        assert r["rule"] == "drop1_25"
        row = daily[r["mode"] + "_" + r["scope"]][r["day"]][r["rule"]]
        assert abs(float(r["before"]) - float(row["return_krw"])) < 1e-11
        row["return_krw"] = r["corrected"]
    for r in rows("stocks"):
        if r["pair"] == "four-five":
            stock[r["mode"] + "_" + r["scope"]].append(
                [r["ticker"], round(-100 * float(r["amount"]), 7)]
            )
    panels = {}
    for tag, items in sorted(daily.items()):
        nav = [1.0] * len(KEYS)
        high = nav.copy()
        dd = [0.0] * len(KEYS)
        data = []
        for t, v in sorted(items.items()):
            assert all(k in v for k in KEYS)
            session = [float(v[k]["return_krw"]) for k in KEYS]
            nav = [x * (1 + g) for x, g in zip(nav, session)]
            high = [max(a, b) for a, b in zip(high, nav)]
            dd = [min(d, b / a - 1) for a, b, d in zip(high, nav, dd)]
            data.append(
                [
                    t[5:].replace("-", "/"),
                    [round(100 * (x - 1), 7) for x in nav],
                    [round(100 * x, 7) for x in session],
                    [v[k]["reference"] for k in KEYS[:2]],
                    [v[k]["changed"] == "True" for k in KEYS[:2]],
                    [v[k]["held_after_trade"] for k in KEYS[:2]],
                ]
            )
        assert abs(sum(x[1] for x in stock[tag]) - 100 * (nav[0] - nav[1])) < 0.00002
        panels[tag] = dict(
            data=data,
            dd=[round(100 * x, 7) for x in dd],
            stock=sorted(stock[tag], key=lambda z: -abs(z[1])),
        )
    assert len(panels) == 15
    by = defaultdict(lambda: defaultdict(dict))
    for name in ("sensitivity", "adopt_starts"):
        for r in rows(name):
            if r["rule"] not in KEYS[:3] or r["mode"] == "open":
                continue
            if name == "adopt_starts" and r["mode"] != "paper":
                continue
            key = "_".join([r["mode"], r.get("fill", "usual"), r["h"]])
            by[key][r["start"][5:].replace("-", "/"), r["end"][5:].replace("-", "/")][r["rule"]] = (
                float(r["gain"])
            )
    roll = {
        key: [
            [a, b, *[round(100 * values[k], 7) for k in KEYS[:3]]]
            for (a, b), values in sorted(v.items())
        ]
        for key, v in by.items()
    }
    assert len(roll) == 22
    bridge = {
        r["rule"]: [round(float(r[k]) * 100, 7) for k in ("prior", "late", "dec", "gap")]
        for r in rows("account_bridge")
        if r["fill"] == "usual"
    }
    return json.dumps(
        [panels, roll, [bridge[k] for k in KEYS[:3]]],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


HTML = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5종목과 4종목 동일비중 · 야간 데스크</title>
<style>
:root{--navy:#12273d;--muted:#546579;--line:#dbe2e8;--five:#007467;--four:#a64513;--gray:#627387;--paper:#f1f4f6}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--navy);font:15px/1.55 system-ui,"Malgun Gothic",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
main,header>div,footer{max-width:1136px;margin:auto;padding:0 26px}header{background:#12273d;color:white;padding:24px 0 26px}header>div,.spread,.line,.seg{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.spread,header>div{justify-content:space-between}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,4vw,36px);letter-spacing:-.045em;font-weight:770;line-height:1.3;margin-top:6px}
h2{font-size:20px;line-height:1.4;letter-spacing:-.04em}h3{font-size:15px;font-weight:700}p,small,summary,footer,.note{color:var(--muted);font-size:13px}.eyebrow{font:700 12px/1.4 system-ui;letter-spacing:.125em;color:#83dccc}header .meta{font-size:13px;color:#d4e3ed}
main{padding-top:20px}section,.panel{background:white;border:1px solid var(--line);border-radius:14px;padding:21px 23px;margin-bottom:16px}
select,button,input{font:inherit;max-width:100%;color:inherit}button,select{background:#fff;border:1px solid #b9c6d2;padding:8px 13px;border-radius:8px;cursor:pointer;font-size:14px;font-weight:650}select{min-height:40px}button:hover:not(:disabled){background:#edf3f8}button:disabled,select:disabled{opacity:.55;cursor:default}input{accent-color:#196c88}*:focus-visible{outline:3px solid #388ff3;outline-offset:3px}
.seg{gap:2px;padding:3px;border-radius:10px;background:#edf1f5}.seg button{border:0;background:transparent;padding:8px 15px}.seg button[aria-pressed=true]:not(:disabled),.seg button[aria-pressed=true]:hover{background:var(--navy);color:white}
#context{margin-top:11px}#tiles{display:grid;gap:10px;grid-template-columns:repeat(4,1fr);margin:18px 0 22px}
.stat{border:1px solid var(--line);border-top:3px solid var(--c);border-radius:10px;padding:11px 16px 12px;min-width:0}.stat strong{display:block;color:var(--c);font-weight:760;font-size:clamp(22px,3.2vw,31px);line-height:1.45;letter-spacing:-.045em}.stat h3{font-size:14px}.stat:last-child{background:#eef5fa;border-color:#deebf5;border-top-color:#264765}
.key{display:inline-block;vertical-align:middle;width:10px;height:10px;border-radius:50%;background:var(--c);margin-right:6px}.chart{position:relative;margin:6px 0 4px;min-width:0}#chart{width:100%;height:286px;display:block;touch-action:pan-y;cursor:crosshair}
svg text{font-size:12px;font-family:system-ui,sans-serif;fill:#506278}svg polyline{fill:none;stroke-linejoin:round;stroke-linecap:round}#cursor{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:13px;align-items:center}#cursor button{padding:4px 12px}#day{width:100%;margin:0;cursor:pointer}
#point{margin-top:15px;padding:15px;border-radius:10px;background:#f5f8fa}.mono{font:650 13px/1.6 ui-monospace,Consolas,monospace;letter-spacing:.015em}.names{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:8px}.names b{font-size:13px;min-width:56px}.names i{font-style:normal;display:inline-block;background:#e5ebf1;padding:2px 6px;border-radius:5px}.names i.out{color:var(--c);box-shadow:inset 0 0 0 1px var(--c);background:white}.names i.idle{ text-decoration:line-through;opacity:.68}
#point p{margin-top:8px}.two{display:grid;grid-template-columns:1.08fr 1fr;gap:16px}.two>section{min-width:0}.two p{margin-top:6px}.ticker{display:grid;grid-template-columns:57px 1fr 83px;gap:10px;align-items:center;margin:6px 0;font-size:13px}.ticker .bar{position:relative;background:linear-gradient(90deg,transparent 49.6%,#cbd6dd 49.6%,#cbd6dd 50.4%,transparent 50.4%);height:19px}.bar i{height:11px;position:absolute;top:4px;border-radius:3px}.ticker strong{text-align:right}.up{color:var(--five)}.dn{color:var(--four)}.tally{padding-top:10px;margin-top:12px;border-top:1px solid var(--line)}
#bars{margin-top:14px}.compact{font-size:13px;padding:6px 10px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:10px 6px;border-bottom:1px solid #e2e8ef}td:first-child,th:first-child{text-align:left}th{font-size:12px;color:var(--muted)}td:first-child{font-weight:620}tr:last-child td{border:none}
#roll .line{margin-top:13px}#rollnote{font-size:14px;margin:13px 0 9px}.picks{display:grid;grid-template-columns:repeat(auto-fit,minmax(62px,1fr));gap:5px;margin-bottom:11px}.picks button{display:flex;align-items:center;flex-direction:column;gap:4px;font-size:13px;padding:8px 1px;border:1px solid transparent;border-radius:7px}.picks .up{background:#e4f3ee}.picks .dn{background:#fff0e4}.picks button[aria-pressed=true]{outline:2px solid #1a3956;outline-offset:0}#pick{padding:12px;background:#f3f6fa;border-radius:9px;margin-bottom:9px}
summary{cursor:pointer;font-weight:700;margin:10px 0}footer{padding-bottom:24px}a{color:#135578}label{font-size:14px;font-weight:650}#extra{margin-top:13px}
@media(max-width:760px){main,header>div,footer{padding-left:12px;padding-right:12px}main{padding-top:12px}header{padding:17px 0}section{padding:16px 13px;margin-bottom:12px}#tiles{grid-template-columns:repeat(2,1fr);gap:7px}.stat{padding:10px}.stat h3,.stat small{font-size:12px}.two{grid-template-columns:minmax(0,1fr);gap:0}#chart{height:238px}#point{padding:12px}.seg button{padding:7px 10px}.names{gap:4px}.names b{min-width:49px}.names i{padding:1px 4px}td,th{padding:8px 3px;font-size:12px}.spread{gap:8px}h2{font-size:18px}p,small{font-size:12px}#point .mono{font-size:12px}.ticker{grid-template-columns:48px 1fr 74px}}
@media print{body{background:white}section{break-inside:avoid}header{background:white;color:var(--navy)}.seg,button,input,#cursor{display:none}.picks button{display:flex}#chart{height:200px}}
</style></head>
<body><header><div><div><div class="eyebrow">GBRC &nbsp;/&nbsp; 야간 데스크 &nbsp;·&nbsp; 연구 38</div><h1>5종목 vs 4종목 동일비중</h1></div>
<div class="meta">미국장 2026.12.24 마감 기준<br>원화 복리 · 기본 비용 0% · 모의 비교</div></div></header>
<main>
<section><h2>12월 28일 적용 · 5종목 추적, 상위 4종목 각 25%</h2>
<p>명단 교체일에 다섯째는 추적만 합니다. 아래 표의 ‘다섯째 비움’이 새 규칙이고 ‘독립 4종목’은 별도 비교입니다. 종전 방식은 5종목 역변동성 배분입니다.</p>
<p>12월 17일 개장 전 기록으로 첫째와 둘째의 순서를 바로잡았습니다. 도입일 이후 9일은 저장한 명단을, 더 긴 기간은 두 종목이 함께 1·2위였을 때 순서를 보정한 모의 결과를 표시합니다. <a href="decision/report.md">정정 근거와 한계</a></p></section>
<section><div class="spread"><div class="line"><label for="scope">출발 조건</label><select id="scope">
<option value="dec">12월 · 적격 명단 유지</option><option value="dec_reset">12월 · 1일에 명단 재선정</option>
<option value="dec_fixed">12월 · 7월부터 각자 운용</option><option value="late">12월 14일 · 적격 명단 유지</option>
<option value="paper">12월 14일 · 도입 당시 모의 원장</option><option value="nov">11월 · 적격 명단 유지</option>
<option value="novplus">11월 2일~12월 24일 · 유지</option><option value="nov_fixed">11월 · 7월부터 각자 운용</option>
</select></div><div class="seg" id="modes" role="group" aria-label="교체 가격"><button id="mid" aria-pressed="true">호가 중간값</button><button id="book" aria-pressed="false">매수·매도호가</button></div></div>
<p id="context"></p><div id="tiles" aria-live="polite"></div>
<div class="spread"><h2>누적 수익률</h2><label><input type="checkbox" id="extraLine"> 5개 중 네 자리만 투자한 두 경로 표시</label></div>
<p id="extra" hidden><b style="color:#6255bb">보라색은 다섯째</b>, <b style="color:#a2497b">자주색은 첫째</b>를 비운 경우입니다. 5개 명단이 바뀔 때마다 그 안의 순위로 정합니다.</p>
<div class="chart"><svg id="chart" role="img" aria-label="거래일별 누적 수익률"></svg></div>
<div id="cursor"><button id="before" aria-label="이전 거래일">←</button><input id="day" aria-label="거래일 선택" type="range" min="0" step="1" max="17" value="17"><button id="after" aria-label="다음 거래일">→</button></div>
<div id="point" aria-live="polite"></div></section>
<div class="two">
<section><div class="spread"><h2>어느 종목이 차이를 냈나</h2><button id="all" class="compact" aria-expanded="false">전체 보기</button></div>
<p>5종목 수익률에서 4종목 수익률을 뺀 차이에 대한 기여도입니다. 두 방식이 보유한 모든 종목을 포함합니다.</p>
<div id="bars"></div><div id="barTotal" class="tally spread"></div>
</section>
<section><h2>4개를 고르는 기준</h2><p>독립적으로 4개를 추적하거나, 5개 명단을 추적하면서 명단 교체 시 한 자리를 비웠습니다. 투자한 네 자리의 목표 비중은 각각 25%입니다.</p>
<table><thead><tr><th>방식</th><th>누적</th><th>최대낙폭</th><th>5개 대비</th></tr></thead><tbody id="other"></tbody></table>
<div id="diagnosis" class="tally"></div>
<details><summary>명단과 비중이 바뀌는 시점</summary>
<p>직전 확정 미국장의 거래량 순위로 상위 25위 안의 적격 종목을 유지합니다. 명단 변경일에만 비중을 맞춥니다. 익절한 자리는 다음 교체까지 달러 현금입니다. 종전 방식은 변동성의 역수로 나누고 종목당 비중을 25%로 제한합니다.</p></details>
</section></div>
<section><div class="spread"><h2>12월 14일에 바꿨다면</h2><button id="seePaper" class="compact">도입 뒤 9일 비교하기</button></div>
<p>이 표는 당시 모의 원장의 12월 11일까지 경로를 그대로 둡니다. 종전 방식 이외의 두 방식은 14일부터 같은 시가로 교체한 추정치입니다. 위 가상 경로와 출발일이 다릅니다.</p>
<table><thead><tr><th>방식</th><th>1~11일</th><th>14~24일</th><th>12월 누계</th><th>종전 방식 대비</th></tr></thead><tbody id="bridge"></tbody></table>
<p>12월 전반 9일 중 6일은 원장 재구성분입니다. 전반과 후반을 복리로 연결해 계산했습니다.</p></section>
<section id="roll"><h2>전환 날짜를 바꾸면</h2>
<p>위 차트와 별개로, 각 날짜에 종전 방식에서 전환한 후의 결과를 비교합니다. 초록색은 5종목, 주황색은 4종목이 앞섰다는 뜻입니다.</p>
<div class="line"><select id="sample" aria-label="전환 가격"><option value="mid_usual">중간값 · 11월 이후</option><option value="book_usual">양방향 호가 · 11월 이후</option>
<option value="book_first">양방향 호가 · 첫 돌파 확인</option><option value="book_retry">양방향 호가 · 재돌파 허용</option><option value="book_better">양방향 호가 · 유리한 가격 반영</option>
<option value="paper_usual">도입일 이후 모의 원장 추정</option></select>
<select id="horizon" aria-label="전환 후 기간"><option value="5">5거래일</option><option value="10" selected>10거래일</option><option value="20">20거래일</option><option value="end">12월 24일까지</option></select></div>
<div id="rollnote"></div><div id="picks" class="picks"></div><div id="pick" aria-live="polite"></div>
<p>각 칸은 시작일과 격차(5종목 − 4종목, %p)입니다. 구간이 서로 겹치므로 독립 시행 수로 해석할 수 없습니다. 12월 24일까지의 비교는 기간 길이도 다릅니다.</p></section>
</main>
<footer>7월부터 재구성한 가상 경로와 12월 14일 도입한 모의 원장을 구분했습니다. 실제 체결 또는 미래 수익을 보장하지 않습니다. <a href="report.md">분석 보고서</a> · <a href="decision/windows.csv">순위 보정 결과</a> · <a href="profiles.csv">기존 비교표</a> · <a href="stocks.csv">전체 기여도</a></footer>
<noscript>자바스크립트를 활성화하거나 분석 보고서를 열어 주세요.</noscript>
<script>
const [panels,rolling,bridge]=__PAYLOAD__;
const $=id=>document.getElementById(id),colors=['#007467','#a64513','#627387','#6255bb','#a2497b'],titles=['5종목 · 각 20%','4종목 · 각 25%','종전 · 역변동성','다섯째 비움','첫째 비움'];
const val=(x,u='%')=>(Math.abs(x)<0.005?'':x>0?'+':'−')+Math.abs(x).toFixed(2)+u;
const gap=x=>val(x,'%p'),tone=x=>Math.abs(x)<1e-6?'':x>0?'up':'dn';
let mode='mid',v,index=0,expanded=false;
const note={dec:'12월 1일 직전 종전 방식 잔고에서 적격 종목을 이어받습니다.',dec_reset:'12월 1일에 잔고와 평단은 그대로 두고 적격 명단만 다시 뽑습니다.',
nov:'11월 2일 직전 종전 방식에서 바꿔 11월 말까지 봅니다.',novplus:'11월 2일에 한 번 바꿔 12월 24일까지 그대로 운용합니다.',
late:'7월부터 재구성한 종전 방식 잔고에서 12월 14일에 바꿉니다. 도입 당시 모의 원장과 출발 명단이 다릅니다.',
paper:'당시 모의 원장 가격을 사용했습니다. 종전 방식만 기록값이고 나머지는 같은 기간의 달러 성과 차이를 반영한 추정입니다.',
fixed:'7월 1일부터 각 방식을 계속 사용한 경로에서 해당 월만 잘라 봅니다.'};
function display(){
 const scope=$('scope').value,paper=scope==='paper';
 v=panels[(paper?'paper':mode)+'_'+scope];const d=v.data,n=d.length,a=d[n-1][1],diff=a[0]-a[1];
 for(const k of ['mid','book']){$(k).disabled=paper;$(k).setAttribute('aria-pressed',String(!paper&&k===mode))}
 $('context').textContent=(note[scope]||note.fixed)+(paper?'':mode==='book'?' 개장 1·5·15분 매수는 매도호가, 매도는 매수호가로 계산했습니다.':' 개장 1·5·15분의 양방향 호가 중간값으로 계산했습니다.')+' · '+n+'거래일';
 const win=d.filter(x=>x[2][0]>x[2][1]+1e-7).length;
 const stat=(title,amount,meta,c)=>`<div class="stat" style="--c:${c}"><h3>${title}</h3><strong>${amount}</strong><small>${meta}</small></div>`;
 $('tiles').innerHTML=[0,1,2].map(i=>stat('<span class="key"></span>'+titles[i],val(a[i]),'최대낙폭 '+val(v.dd[i]),colors[i])).join('')+stat('5종목 − 4종목',gap(diff),'5종목 우세 '+win+'일 / '+n+'일','#264765');
 $('day').max=n-1;index=n-1;$('day').value=index;
 $('other').innerHTML=[3,4,1,0,2].map(i=>`<tr><td><span class="key" style="--c:${colors[i]}"></span>${['5종목','독립 4종목','종전 방식',...titles.slice(3)][i]}</td><td>${val(a[i])}</td><td>${val(v.dd[i])}</td><td>${i===0?'기준':gap(a[i]-a[0])}</td></tr>`).join('');
 const cnt=d.filter(x=>x[3][1].split(' ').every(k=>x[3][0].split(' ').includes(k))).length;
 $('diagnosis').innerHTML=`<h3>명단 비교</h3><p>${n}일 중 ${cnt}일은 4종목이 모두 5종목 명단에 있었습니다. 명단 변경은 5종목 ${d.filter(x=>x[4][0]).length}회, 4종목 ${d.filter(x=>x[4][1]).length}회였습니다.</p><p>두 방식의 격차에는 비중, 편입 종목, 교체 시점과 익절 뒤 남은 현금이 함께 반영됩니다.</p>`;
 $('barTotal').innerHTML='<b>전체 '+v.stock.length+'종목 합계</b><b class="'+tone(diff)+'">'+gap(diff)+'</b>';
 draw();bars();
}
function bars(){
 const lim=Math.max(...v.stock.map(x=>Math.abs(x[1])),.01);
 $('bars').innerHTML=v.stock.slice(0,expanded?v.stock.length:7).map(([k,x])=>`<div class="ticker"><b class="mono">${k}</b><div class="bar"><i style="background:${colors[x>=0?0:1]};${x>=0?'left':'right'}:50%;width:${Math.abs(x)*49/lim}%"></i></div><strong class="${tone(x)}">${gap(x)}</strong></div>`).join('');
 $('all').textContent=expanded?'접기':'전체 보기';$('all').setAttribute('aria-expanded',String(expanded));
}
function draw(){
 const svg=$('chart'),W=svg.clientWidth,H=svg.clientHeight,lo=49,hi=W-13,bottom=H-29,extra=$('extraLine').checked,n=v.data.length;
 if(W<100)return;
 $('extra').hidden=!extra;const ids=extra?[3,4,2,1,0]:[2,1,0];
 const points=[Array(5).fill(0),...v.data.map(r=>r[1])];
 const values=points.flatMap(r=>ids.map(i=>r[i])),cap=Math.max(...values),floor=Math.min(...values);
 const step=[.25,.5,1,2,3,4,5,10,20].find(t=>(cap-floor)/t<=5.3)||20;
 const mx=Math.ceil(cap/step)*step,mn=Math.floor(floor/step)*step;
 const x=i=>lo+i*(hi-lo)/n,y=b=>bottom-(b-mn)*(bottom-16)/(mx-mn||1);
 let shape='';
 for(let b=mn;b<=mx;b+=step)shape+=`<line x1="${lo}" x2="${hi}" y1="${y(b)}" y2="${y(b)}" stroke="${b===0?'#95a3b0':'#e1e6ed'}"/><text x="${lo-8}" y="${y(b)+4}" text-anchor="end">${b}%</text>`;
 let ticks=Math.min(n,Math.max(3,Math.floor((hi-lo)/97)));
 for(let t=0;t<=ticks;t++){
 const i=Math.round(t*n/ticks);
 shape+=`<text x="${x(i)}" y="${H-6}" text-anchor="${i===n?'end':'middle'}">${i===0?'시작':v.data[i-1][0]}</text>`;
 }
 shape+=`<line x1="${x(index+1)}" x2="${x(index+1)}" y1="6" y2="${bottom}" stroke="#91a0ae" stroke-dasharray="3,3"/>`;
 for(const i of ids){
 const coords=points.map((r,j)=>x(j).toFixed(2)+','+y(r[i]).toFixed(2)).join(' ');
 shape+=`<polyline points="${coords}" stroke="${colors[i]}" stroke-width="${i<2?2.9:2}" stroke-dasharray="${i===2?'6,4':i>2?'2,3':'none'}"/><circle cx="${x(index+1)}" cy="${y(points[index+1][i])}" r="4.8" fill="${colors[i]}" stroke="white" stroke-width="1.5"/>`;
 }
 svg.setAttribute('viewBox','0 0 '+W+' '+H);svg.innerHTML=shape;
 const [date,a,s,lists,change,held]=v.data[index];
 $('day').setAttribute('aria-valuetext',date);
 $('before').disabled=index===0;$('after').disabled=index===n-1;
 const line=i=>`<div class="names" style="--c:${colors[i]}"><b style="color:var(--c)">${i===0?'5종목':'4종목'}</b>${lists[i].split(' ').map(k=>'<i class="mono '+(lists[1-i].split(' ').includes(k)?'':'out ')+(held[i].split(' ').includes(k)?'':'idle')+'">'+k+'</i>').join('')} <small>${change[i]?'교체':'유지'} · 당일 ${val(s[i])} · 누적 ${val(a[i])}</small></div>`;
 $('point').innerHTML=`<div class="spread"><h3>${date} 기준 명단</h3><b class="${tone(a[0]-a[1])}">누적 차이 ${gap(a[0]-a[1])}</b></div>${line(0)}${line(1)}<p>종전 방식 누적 ${val(a[2])}${extra?' · 다섯째 비움 '+val(a[3])+' · 첫째 비움 '+val(a[4]):''}</p><p>테두리는 한쪽 명단에만 있는 종목입니다. 취소선은 교체 직후 해당 종목이 모두 현금인 상태입니다. 차트나 슬라이더로 다른 날을 확인하세요.</p>`;
}
function move(i){index=Math.min(v.data.length-1,Math.max(0,i));$('day').value=index;draw()}
$('day').oninput=()=>move(+$('day').value);
$('before').onclick=()=>move(index-1);$('after').onclick=()=>move(index+1);
function locate(e){const b=$('chart').getBoundingClientRect();move(Math.round((e.clientX-b.left-49)*v.data.length/(b.width-62))-1)}
$('chart').onpointermove=e=>{if(e.pointerType==='mouse')locate(e)};$('chart').onclick=locate;
$('scope').onchange=display;for(const x of ['mid','book'])$(x).onclick=()=>{mode=x;display()};
$('all').onclick=()=>{expanded=!expanded;bars()};$('extraLine').onchange=draw;
window.addEventListener('resize',()=>{if(v)draw()});
function switchDates(){
 const sample=$('sample').value,paper=sample==='paper_usual',h=$('horizon');
 for(const o of h.options)o.disabled=paper&&['10','20'].includes(o.value);
 if(h.selectedOptions[0].disabled)h.value='5';
 const r=rolling[sample+'_'+(h.value==='end'?'0':h.value)],N=r.length,win=r.filter(x=>x[2]-x[3]>1e-7).length,loss=r.filter(x=>x[2]-x[3]<-1e-7).length;
 const beat=i=>r.filter(x=>x[i]>x[4]+1e-7).length;
 $('rollnote').innerHTML=`<b>시작일 ${N}개</b> &nbsp; <b class="up">5종목 우세 ${win}회</b> · <b class="dn">4종목 우세 ${loss}회</b> · 동률 ${N-win-loss}회 &nbsp;|&nbsp; 종전 방식을 앞선 횟수는 5종목 ${beat(2)}회, 4종목 ${beat(3)}회`;
 $('picks').innerHTML=r.map(([t,u,a,b])=>`<button aria-pressed="false" class="${tone(a-b)}"><small>${t}</small>${val(a-b,'')}</button>`).join('');
 const buttons=Array.from($('picks').querySelectorAll('button'));
 function choose(i){const [t,u,a,b,c]=r[i];buttons.forEach((el,j)=>el.setAttribute('aria-pressed',String(i===j)));
 $('pick').innerHTML=`<b>${t} ~ ${u}</b> &nbsp; 5종목 ${val(a)} &nbsp;·&nbsp; 4종목 ${val(b)} &nbsp;·&nbsp; 종전 방식 ${val(c)} &nbsp;·&nbsp; <b class="${tone(a-b)}">차이 ${gap(a-b)}</b>`}
 buttons.forEach((el,i)=>el.onclick=()=>choose(i));choose(Math.max(0,r.findIndex(x=>x[0]==='12/01')));
}
$('sample').onchange=switchDates;$('horizon').onchange=switchDates;
$('bridge').innerHTML=[2,0,1].map(i=>'<tr><td>'+['5종목','4종목','종전 방식'][i]+'</td><td>'+val(bridge[i][0])+'</td><td>'+val(bridge[i][1])+'</td><td><b>'+val(bridge[i][2])+'</b></td><td>'+(i===2?'기준':gap(bridge[i][3]))+'</td></tr>').join('');
$('seePaper').onclick=()=>{$('scope').value='paper';display();$('scope').scrollIntoView({block:'center'});$('scope').focus()};
display();switchDates();
</script></body></html>
"""


if __name__ == "__main__":
    data = build()
    assert "<" not in data
    html = HTML.replace("__PAYLOAD__", data)
    (HERE / "compare.html").write_bytes(html.encode("utf-8"))
    print("offline HTML", len(html.encode("utf-8")))
