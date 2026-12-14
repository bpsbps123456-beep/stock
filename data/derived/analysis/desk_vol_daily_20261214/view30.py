"""Build a compact self-contained Korean browser comparison from the verified CSVs."""

from __future__ import annotations
import json
import study30 as s
import account30
import stress30


def data():
    assert account30.seal() == "5bb212f57217" and stress30.seal() == "62cd922e532e"
    indices = {v: str(k) for k, v in s.GRID.items()}
    columns = ("ret", "dd", "fee10", "fee25", "usd", "low", "worst", "trades", "exits")
    out = {}
    for table in ("grid", "account", "verified"):
        for row in s.read(table).itertuples():
            if table == "verified":
                mode = row.policy
                if mode == "reported":
                    continue
            else:
                mode = row.mode
                if table == "account":
                    mode = "cash" if row.mode == "open" else "fresh"
            group = out.setdefault(mode, {}).setdefault(row.period, {}).setdefault(row.model, {})
            key = indices[row.rule]
            values = [round(float(getattr(row, field)), 8) for field in columns]
            if key in group:
                assert values == group[key]
            group[key] = values
    assert all(len(a[m]) == 85 for d in out.values() for a in d.values() for m in s.M)
    return out


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>매일 점검하는 방어 5종목 · 익절 배수 비교</title>
<style>
:root{--bg:#f2f3ef;--ink:#1b312e;--sub:#526762;--line:#d8dfd9;--teal:#006951;--violet:#7046b1;--soft:#e2f4ed;--panel:white}
*{box-sizing:border-box}body{color:var(--ink);background:var(--bg);font:15px/1.58 system-ui,"Malgun Gothic",sans-serif;margin:0;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1120px;padding:30px clamp(12px,3vw,36px) 44px;margin:auto}h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.05em;line-height:1.27}h2{font-size:17px;letter-spacing:-.025em}
.kicker{letter-spacing:.12em;font-size:12px;color:var(--teal);font-weight:750;margin-bottom:8px}
p,.meta,small{color:var(--sub);font-size:13px}.meta{margin-top:8px}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;justify-content:space-between}
section,aside{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:clamp(14px,2.4vw,24px);margin-top:16px}
select,button{background:var(--panel);font:inherit;font-size:14px;border:1px solid #b2c1b9;border-radius:8px;padding:7px 11px;color:var(--ink);cursor:pointer}
select{min-width:130px;max-width:100%}label{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--sub)}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}button:hover,select:hover{border-color:var(--teal)}:focus-visible{outline:3px solid #2c83dd;outline-offset:3px}
#levels,.fields{display:flex;gap:6px;flex-wrap:wrap}.fields{gap:12px;margin-top:18px}.stats{display:grid;grid-template-columns:1fr 1fr .85fr;gap:12px;margin:16px 0 10px}
.stat{display:grid;gap:2px;border-left:3px solid var(--teal);padding-left:14px;line-height:1.5}.stat strong{font-size:clamp(24px,3.5vw,34px);font-weight:680;letter-spacing:-.04em;color:var(--teal)}
.stat span{font-weight:650}.stat:nth-child(2){border-color:var(--violet)}.stat:nth-child(2) strong{color:var(--violet)}.stat:last-child{border-color:#9aa9a2}.stat:last-child strong{color:var(--ink)}
.graph{display:block;width:100%;height:282px;cursor:crosshair;touch-action:pan-y}.graph text{font:12px system-ui,sans-serif;fill:var(--sub)}.axis{font-size:12px;display:flex;justify-content:space-between;color:var(--sub)}
input{accent-color:var(--teal)}#slider{display:block;width:calc(100% - 80px);margin:2px 16px 10px 55px;cursor:pointer}
.callout{background:#f2f6f2;border-radius:10px;padding:12px 15px;margin-top:14px}#note{margin-top:8px}
.scroll{overflow-x:auto;max-width:100%}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:13.5px;margin-top:13px}th,td{padding:10px 9px;border-bottom:1px solid var(--line)}th{font-weight:600}th:first-child{text-align:left}
th:first-child{position:sticky;left:0;background:var(--panel);z-index:1}thead th{color:var(--sub);font-size:12.5px}tr.active,tr.active th{background:var(--soft);color:var(--teal)}
details{margin-top:14px}summary,a{color:var(--teal);cursor:pointer;font-weight:600}details p{margin:10px 0}footer{margin-top:16px;color:var(--sub);font-size:12.5px}#readout{font-size:23px;font-weight:750;color:var(--teal)}
@media(max-width:620px){.stats{grid-template-columns:1fr 1fr}.stat{padding-left:8px}.stat:last-child{grid-column:1/-1;display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}.stat:last-child strong{font-size:19px}.stat span,.stat small{font-size:12px}button{padding:6px 9px;font-size:13px}.graph{height:240px}.fields label{justify-content:space-between;width:100%}.fields select{min-width:65%}.row{gap:8px}#levels{gap:4px}th,td{padding:8px 6px}}
</style>
</head>
<body>
<main>
<div class="kicker">GBRC　 /　야간 데스크　·　2026.12.14</div>
<h1>방어 5종목, 어느 지점에서 익절할까?</h1>
<p class="meta">전일 종가로 매일 점검　·　0.5~2.5배를 0.025배씩 비교　·　원화 복리, 추가 비용 0%</p>
<div class="fields">
<label>실험 조건<select id="mode">
<option value="quote">기존 보유 · 호가 교체</option><option value="fresh">11월 현금 출발 · 호가 교체</option>
<option value="cash">11월 현금 출발 · 시가 교체</option><option value="first">첫 돌파 분 매수호가 확인</option>
<option value="any">후속 1분까지 확인 · 사후 참고</option><option value="qstrict">1분봉 종가 확인</option>
<option value="enable">11월부터 익절만 도입</option><option value="open">기존 보유 · 시가 교체</option>
<option value="lag">하루 늦은 시가 교체</option></select></label>
<label>평가 기간<select id="period"><option value="Nov+">11/2~12/11 · 29일</option><option value="Nov">11월 · 20일</option>
<option value="Dec">12월 · 9일</option><option value="Q4">4분기 · 51일</option><option value="H2">하반기 · 115일</option></select></label>
<label>그래프<select id="metric"><option value="0">누적 수익률</option><option value="1">최대낙폭</option></select></label>
</div>
<section>
<div class="row"><div><h2>변동성 <output id="readout" for="slider">1배</output></h2></div><div id="levels"></div></div>
<div class="stats" aria-live="polite">
<div class="stat"><span>결합 5개 · 실선</span><strong id="pa"></strong><small id="pa2"></small></div>
<div class="stat"><span>업종 보정 5개 · 점선</span><strong id="se"></strong><small id="se2"></small></div>
<div class="stat"><span>결합 · 익절 없음</span><strong id="no"></strong><small id="no2"></small></div>
</div>
<svg id="plot" class="graph" role="img" aria-label="81개 익절 배수별 두 모델의 수익률"></svg>
<input type="range" id="slider" min="20" max="100" value="40" step="1" aria-label="변동성 배수, 방향키로 0.025배씩 이동">
<p class="axis">그래프를 누르거나 슬라이더를 움직여 보세요. 기본 데스크는 결합 5개·1배입니다.</p>
<div class="callout"><b id="example"></b><p id="note"></p></div>
</section>
<section>
<div class="row"><h2>배수별 수익과 낙폭</h2><label>표에 표시할 모델<select id="model"><option value="pair5">결합 5개</option><option value="sector5">업종 보정 5개</option></select></label></div>
<p class="meta">수익과 낙폭은 세 실행 시각의 평균입니다. 오른쪽 두 열에서 편도 비용을 추가한 결과도 볼 수 있습니다.</p>
<div class="scroll" tabindex="0"><table><thead><tr><th>조건</th><th>수익률</th><th>최대낙폭</th><th>최저 시각 수익</th><th>달러 수익</th><th>익절 건수</th><th>편도 0.1%</th><th>편도 0.25%</th></tr></thead><tbody id="body"></tbody></table></div>
<details id="all"><summary>0.025배 간격 전체 81개 펼치기</summary><p>펼치면 위 표에서 81개 배수와 4개 비교 기준을 한 번에 읽을 수 있습니다.</p></details>
</section>
<aside>
<h2>숫자를 읽을 때</h2>
<p class="meta">직전 20거래일의 하루 수익률이 평균에서 얼마나 흩어졌는지 표본표준편차로 계산했습니다. 1배에서 3%면 평균 매입단가보다 3% 높은 당일 지정가로 전량 익절합니다. 실제 체결을 보장하지 않습니다.</p>
<p class="meta">11월 2일에 현금으로 다시 시작한 호가 계좌의 결합 1배 수익률은 +8.66%입니다. 이전 보유를 잇는 +14.31%와 출발 명단과 매입단가가 다릅니다. 첫 돌파 분 매수호가를 요구하면 기존 보유 1배가 +11.69%, 0.8배가 +12.14%였습니다.</p>
<p class="meta">10~11월로 정한 결합 1배를 12월부터 운영한 9거래일은 +1.77%, 같은 선발법의 익절 없음은 +1.64%였습니다. 화면의 12월 필터는 선택한 계좌의 보유를 이어 갑니다.</p>
<p class="meta">기존 월초 7종목은 사후에 복원한 명단입니다. 8% 제한은 명단에서 빠질 때까지 재진입을 막고, 8% 일반은 다음 명단 교체 때 재진입할 수 있습니다. 전일 반영 2%는 전일 종가와 평균단가 중 높은 값에 2%를 더합니다.</p>
</aside>
<footer>미국 거래일 기준 2026년 12월 11일 마감까지　·　같은 자료의 30번째 탐색　·　과거 모의 결과<br>
<a href="report.md">연구 보고서</a>　<a href="grid.csv">전체 실험 CSV</a>　<a href="account.csv">현금 출발 CSV</a>　<a href="verified.csv">체결 검산 CSV</a></footer>
</main>
<script>
'use strict';
const data=__ROWS__;
const $=s=>document.getElementById(s);
const pct=v=>(v>0?'+':'')+(100*v).toFixed(2)+'%';
const mult=k=>Number((k/40).toFixed(3))+'배';
const tags={'-1':'익절 없음','-2':'+8% 제한','-3':'+8% 일반','-4':'전일 반영 2%'};
const note={quote:'보유를 이어 가며 개장 5·15·25분 후 양방향 호가로 교체하고 4분 뒤부터 익절을 확인했습니다.',
 fresh:'11월 2일에 현금으로 새로 시작한 호가 계좌입니다. 12월에도 이 계좌를 이어 갑니다.',
 cash:'11월 2일에 현금으로 새로 시작해 시가에 교체한 계좌입니다. 데스크 모의계좌는 익절 시작을 개장 15분 후로 고정합니다.',
 first:'지정가보다 1센트 더 오른 첫 1분봉에서 매수호가도 지정가 이상이어야 체결로 계산했습니다.',
 any:'첫 확인 실패 시 이후 재돌파한 봉 중 종가가 가장 높은 1분을 더 확인한 사후 분석입니다.',
 qstrict:'호가로 교체하고 1분봉 종가도 지정가보다 1센트 이상 높아야 매도를 인정했습니다.',
 open:'시가에 교체하고 개장 5·15·25분 뒤부터 정규장 익절을 확인했습니다.',
 lag:'종목 교체와 방어 전환을 한 거래일 늦춘 뒤 시가로 교체했습니다.',
 enable:'기존의 종목과 매입단가를 이어 가되 11월부터 익절 규칙을 적용했습니다.'};
const sequence=Array.from({length:81},(_,i)=>i+20);
let key=40;
const pick=()=>data[$('mode').value][$('period').value];
function level(k){key=Math.min(100,Math.max(20,Math.round(k)));$('slider').value=key;show()}
for(const k of [32,36,40,44,48,80]){
 const b=document.createElement('button');b.textContent=mult(k);b.dataset.key=k;b.onclick=()=>level(k);$('levels').append(b)
}
function plot(x){
 const host=$('plot'),w=Math.max(230,host.clientWidth),h=host.clientHeight,lo=52,hi=w-18,top=18,end=h-26;
 const idx=Number($('metric').value),a=x.pair5,b=x.sector5,base=a[-1][idx];
 host.setAttribute('aria-label','81개 배수별 '+(idx?'최대낙폭':'수익률')+' 선 그래프');
 const ys=[base,...sequence.flatMap(k=>[a[k][idx],b[k][idx]])],bot=Math.min(...ys),max=Math.max(...ys);
 const step=[.0025,.005,.01,.02,.025,.05,.1,.2,.25,.5,1].find(v=>(max-bot)/v<=5);
 const low=Math.floor(bot/step)*step,high=Math.ceil(max/step)*step;
 const X=k=>lo+(hi-lo)*(k-20)/80,Y=v=>end-(end-top)*(v-low)/(high-low||1);
 const add=(tag,props,text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(props))n.setAttribute(k,v); if(text)n.textContent=text;host.appendChild(n)};
 host.replaceChildren();host.setAttribute('viewBox',[0,0,w,h].join(' '));
 for(let v=low;v<=high+1e-8;v+=step){add('line',{x1:lo,y1:Y(v),x2:hi,y2:Y(v),stroke:'#d8dfd9'});add('text',{x:lo-7,y:Y(v)+4,'text-anchor':'end'},Number((v*100).toFixed(2))+'%')}
 for(const k of (w<470?[20,40,60,80,100]:[20,30,40,50,60,70,80,90,100]))add('text',{x:X(k),y:h-5,'text-anchor':'middle'},mult(k));
 add('line',{x1:lo,y1:Y(base),x2:hi,y2:Y(base),stroke:'#899991','stroke-dasharray':'3 3'});
 add('line',{x1:X(key),y1:top,x2:X(key),y2:end,stroke:'#536a61','stroke-dasharray':'3 4'});
 for(const [series,color,dash] of [[b,'#7046b1','6 4'],[a,'#006951','none']]){
  add('polyline',{points:sequence.map(k=>X(k)+','+Y(series[k][idx])).join(' '),fill:'none',stroke:color,'stroke-width':2.5,'stroke-linejoin':'round','stroke-dasharray':dash});
  add('circle',{cx:X(key),cy:Y(series[key][idx]),r:5.8,fill:color,stroke:'#fff','stroke-width':2});
 }
 host.onclick=e=>level(20+80*(e.clientX-host.getBoundingClientRect().left-lo)/(hi-lo));
}
function table(x){
 const list=$('all').open?sequence:[...new Set([32,36,38,39,40,41,42,44,48,80,key])].sort((a,b)=>a-b);
 const body=$('body');body.replaceChildren();
 function tr(name,r,active){
  const row=document.createElement('tr');if(active)row.className='active';
  [name,pct(r[0]),pct(r[1]),pct(r[5]),pct(r[4]),r[8].toFixed(1),pct(r[2]),pct(r[3])].forEach((v,i)=>{
   const c=document.createElement(i?'td':'th');if(!i)c.scope='row';c.textContent=v;row.append(c)
  });body.append(row)
 }
 if(x.old)tr('기존 월초 7개',x.old[-1],false);
 for(const i of [-1,...list,-3,-2,-4])tr(tags[i]||mult(i),x[$('model').value][i],i===key);
}
function show(){
 const modes=data[$('mode').value];
 for(const opt of $('period').options)opt.disabled=!(opt.value in modes);
 if(!modes[$('period').value])$('period').value='Nov+';
 const x=pick();$('readout').textContent=mult(key);$('slider').setAttribute('aria-valuetext',mult(key));
 for(const b of $('levels').children)b.setAttribute('aria-pressed',String(+b.dataset.key===key));
 const i=+$('metric').value;
 for(const [id,item] of [['pa',x.pair5[key]],['se',x.sector5[key]],['no',x.pair5[-1]]]){
  $(id).textContent=pct(item[i]);$(id+'2').textContent=(i?'수익률 ':'최대낙폭 ')+pct(item[1-i])
 }
 const rate=Math.min(12,Math.max(1,key/40*3));
 $('example').textContent='평균단가 $100 · 하루 변동성 3%라면 '+mult(key)+' 익절가는 $'+(100+Math.ceil(rate*100-1e-7)/100).toFixed(2)+'입니다.';
 $('note').textContent=note[$('mode').value];plot(x);table(x)
}
for(const id of ['mode','period','metric','model'])$(id).onchange=show;
$('slider').oninput=e=>level(+e.target.value);$('all').ontoggle=()=>table(pick());
window.addEventListener('resize',()=>plot(pick()));show();
</script>
</body>
</html>
"""


def build(root):
    rows = json.dumps(data(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert "__ROWS__" not in rows and "</script" not in rows
    (root / "compare.html").write_bytes(PAGE.replace("__ROWS__", rows).encode("utf-8"))


if __name__ == "__main__":
    s.run(build)
