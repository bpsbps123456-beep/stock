"""Offline, script-free return comparison with selectable entry windows."""
from study import D, read, pd, np, manifest, dd, total
from html import escape
from html.parser import HTMLParser

a = read()
manifest.verify(D/'audit_manifest.json')
dates = a.groupby('e').ticker.agg(lambda x:' · '.join(x.head(3)))
data = pd.read_csv(D/'comparison.csv',index_col=0)
names = {'K3_Next':'공식 상위 3','K3_T1':'급등주 먼저','Half_T1':'1위 절반 + 급등주 먼저',
         'K1_T1':'1위만 + 급등주 먼저','Model':'개장 23분 학습','EW':'100종목 균등','QQQ':'QQQ'}
colors = ['#155eb8','#00775f','#a65606','#ae3362','#504897','#6a7180','#3c7690']
windows = {'11월 이후':data.loc['2026-11':],'11월':data.loc['2026-11':'2026-11-30'],
           '12월':data.loc['2026-12':],'최근 5일':data.tail(5),'4분기':data.loc['2026-10':],
           '7월 이후':data,'12/10 제외한 12월':data.loc['2026-12':].drop('2026-12-10')}
def pct(x):
    return f'{x:+.2f}%'
def panel(i,z):
    labels = {k:v for k,v in names.items() if z[k].notna().all()}
    z = z[list(labels)]
    perf = ((1+z).cumprod()-1)*100
    hi = max(5,np.ceil(perf.max().max()/5)*5)
    lo = min(-5,np.floor(perf.min().min()/5)*5)
    def height(y):
        return 16+255*(hi-y)/(hi-lo)
    def left(j):
        return 58+810*j/len(z)
    tags = [f'<section id="s{i}"><h2>{z.index[0][5:]} — {z.index[-1][5:]} · {len(z)}회 진입</h2>']
    tags.append('<svg viewBox="0 0 890 308" role="img" aria-label="진입일 순서로 계산한 누적 수익률">')
    for y in sorted(set([*np.linspace(lo,hi,5),0])):
        if y!=0 and abs(height(y)-height(0))<17:
            continue
        h=height(y)
        tags.append(f'<text x="49" y="{h+5}" text-anchor="end">{y:.1f}%</text><path d="M58 {h}H868" stroke="{("#8796a6" if y==0 else "#dce3eb")}"/>')
    for j in np.unique(np.linspace(1,len(z),min(7,len(z)),dtype=int)):
        tags.append(f'<text x="{left(j)}" y="296" text-anchor="middle">{z.index[j-1][5:]}</text>')
    rows = []
    for j,(k,label) in enumerate(labels.items()):
        pts = ' '.join(f'{left(t):.1f},{height(v):.1f}' for t,v in enumerate([0,*perf[k]]))
        color = colors[j]
        tags.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="{3 if j<2 else 1.8}" stroke-linejoin="round"><title>{label}</title></polyline>')
        r=z[k].values
        rows.append(f'<tr><th style="color:{color}">● {label}</th><td><b>{pct(total(r))}</b></td><td>{pct(dd(r))}</td><td>{sum(r>0)}/{len(r)}</td><td>{pct(r.min()*100)}</td></tr>')
    tags.append('</svg><div><table><thead><tr><th>방법</th><th>누적</th><th>최대 낙폭</th><th>수익일</th><th>최악의 날</th></tr></thead>'+''.join(rows)+'</table></div>')
    tags.append('<details><summary>날짜별 상위 3개와 하루 수익률 보기</summary><div><table><tr><th>진입일 · 순위순</th><th>공식</th><th>급등주 먼저</th><th>1위 절반</th><th>1위만</th></tr>')
    for day,row in z.iterrows():
        tags.append(f'<tr><th>{day[5:]}　{escape(dates[day])}</th>'+''.join(f'<td>{pct(r*100)}</td>' for r in row.iloc[:4])+'</tr>')
    return ''.join(tags)+'</table></div></details></section>'

css = ''.join(f'#r{i}:checked~#s{i}{{display:block}}' for i in range(len(windows)))
body = ''.join(f'<input name="w" type="radio" id="r{i}" {"checked" if i==0 else ""}><label for="r{i}">{k}</label>' for i,k in enumerate(windows))
body += ''.join(panel(i,z) for i,z in enumerate(windows.values()))
html = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>나스닥 가속 · 2026년 하반기 비교</title><style>
*{box-sizing:border-box}body{margin:auto;padding:3vw;max-width:1020px;background:#f5f7fa;color:#162c41;font:16px/1.65 system-ui,sans-serif;word-break:keep-all}
small,footer{color:#50647b}h1{font-size:clamp(23px,4vw,35px);line-height:1.3;margin:12px 0}h2{font-size:17px;margin:0 0 16px}
input{position:absolute;opacity:0}label{display:inline-block;font-size:14px;padding:7px 13px;border:1px solid #bbc9da;border-radius:20px;margin:4px 5px 4px 0;cursor:pointer}
input:checked+label{color:white;background:#163e60;border-color:#163e60}input:focus-visible+label{outline:3px solid #de9224}
section{display:none;background:white;border:1px solid #dbe2eb;padding:2.4%;border-radius:18px;margin:16px 0}svg{width:100%;font-size:13px;fill:#43586c}
div{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;border-bottom:1px solid #e3e8ee}th:first-child{text-align:left}tr:hover{background:#f6f8fa}
summary{cursor:pointer;margin:18px 0 6px;color:#155eb8}footer{font-size:14px}
"""+css+"""</style><body><small>GBRC　 /　 나스닥 가속　 /　 2026.12.26 연구</small>
<h1>1위 집중 효과는 11월에 컸습니다</h1>
<p>급등주를 먼저 팔 때 1위 비중을 ⅓에서 절반으로 높이면 11월에는 5.00%p 늘었지만 12월에는 0.01%p 늘었습니다. 최근 5일과 12월 10일을 뺀 결과도 비교해 보세요.</p>
"""+body+"""<footer>미국 진입일 기준 · 12월 23일 진입, 24일 청산까지 · 비용 0% · 과거 모의 비교 · 공식 규칙 유지<br>
공식은 3종목을 같은 금액으로 다음 시가까지 보유합니다. 급등주 먼저는 전날 5·6·7·8% 상승 문턱을 넘은 개수에 따라 ¼씩 개장 25분 뒤(서머타임 30분 뒤)에 팝니다. 1위 절반은 나머지 둘에 ¼씩 둡니다. 낙폭은 하루 수익을 차례로 반영한 값입니다. 장중 저점은 포함하지 않습니다.<br>개장 23분 학습은 11월 이전과 11월에 각각 선택된 같은 모형입니다. 4분기에는 선정 기간이 일부 포함되며, 학습에 쓴 7월부터의 그래프에서는 제외했습니다.</footer></body></html>"""
assert html.count('<section ')==len(windows) and html.count('<polyline ')==len(windows)*len(names)-1
HTMLParser().feed(html)
(D/'compare.html').write_text(html,encoding='utf8')
