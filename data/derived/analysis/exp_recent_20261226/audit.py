"""정본 코드로 11월부터 독립 재생. 분석 명령은 운영 원장에 쓰지 않는다."""
import json
from followup import *

def lock_inputs():
    check_extra()
    lock = R/'replay_manifest.json'
    if not lock.exists():
        manifest.write(lock,[R/'extra_manifest.json',D.soxs_tape.BASE,D.DECISIONS/'2026-12-28.json'],
                       provider='실험 탭 바탕 봉 및 첫 잠금. 바탕은 make_base.py로 생성')
    print(manifest.sha12(manifest.verify(lock)))

def compare_paper():
    # 뒤에 새 줄이 쌓여도 최초 3일만 대조. 이 원장은 방법을 고르는 입력에 쓰지 않는다.
    path = D.ROOT_DIR/'accel_early/ledger.jsonl'
    paper = [json.loads(z) for z in path.read_text(encoding='utf-8').splitlines()[:3]]
    d,arms,_ = accel()
    records = []
    for line in paper:
        assert line['reconstructed']
        i = d.get_loc(line['entry_date'])
        records.append([d[i],line['base'],arms['official'][0,i],line['ret'],arms['tab'][0,i]])
    x = pd.DataFrame(records,columns=['date','ledger','research','ledger_early','research_early'])
    print(x.to_string(index=False))
    assert len(x)==3
    np.testing.assert_allclose(x[['ledger','ledger_early']],x[['research','research_early']],atol=1e-7)
    save(x,'reconstructed')

def main():
    lock_inputs()
    compare_paper()
    s = Switch('lag1')
    tape = D.soxs_tape.base()
    through = D.soxs_tape.day_end('2026-12-24')
    trades = D.rules.play(tape,D.session_start('2026-11-02'),through)
    books = {c:tuple(D.Past(D.book_of(trades,c),w) for w in 'SL') for c in D.CASES}
    soxx = D.closes_of(tape['SOXX'],through)
    locked = json.loads((D.DECISIONS/'2026-12-28.json').read_text(encoding='utf-8'))
    fresh = D.decide(books,soxx,'2026-12-28')
    assert D._round(fresh)['weights']==locked['weights'], (fresh['rates'],locked['rates'])
    days = list(s.d[s.d>='2026-11'])
    t = tape['SOXL'].query('ok').set_index('t').sort_index()
    cut = [pd.Timestamp(d+' 09:40',tz='America/New_York').value for d in days]
    starts = [D.session_start(d) for d in days]
    first = t.index.searchsorted(starts)
    opening = t.index.searchsorted(np.array(cut)-10*D.MIN)
    assert (t.index[opening]+10*D.MIN==cut).all()
    def price(at):
        return t.o.to_numpy()[t.index.searchsorted(at)]
    returns = {}
    detail = {}
    for name,ii in [('first',first),('open',opening)]:
        begin = t.index[ii]
        for late in [0,1,5]:
            for delay in [0,1]:
                returns[f'{name}_{late}_{delay}'] = price(np.array(cut)+delay*D.MIN)/price(begin+late*D.MIN)-1
        detail[name+'_time'] = pd.to_datetime(begin,utc=True).tz_convert('Asia/Seoul').strftime('%H:%M')
        detail[name+'_low'] = [t.l.loc[a:b-1].min()/t.o.loc[a]-1 for a,b in zip(begin,cut)]
    decisions = {d:D.decide(books,soxx,d) for d in days}
    out = D.arms_daily(trades,tape,days[0],through,decisions,'lag1')
    assert out['days']==days
    book = D.book_of(trades,'lag1')
    parts = {id(q):D._slices(q,out['ends'],tape['SOXS' if q['world']=='S' else 'SOXL'],through) for q in book}
    S = books['lag1'][0]
    rates = [S.win(D._asof(d),10) for d in days]
    means = [S.avg(D._asof(d),10) for d in days]
    sig = {d:D.SOXL_SIDE if p is not None and p<=.50 and g<=0 else D.SOXS_SIDE for d,p,g in zip(days,rates,means)}
    def replay(v):
        return D.run(book,parts,0,days,sig,None,v)[0]
    data = pd.DataFrame({'win10':rates,'mean10':means,**detail,'direct':replay(np.ones(len(days)))-replay(np.zeros(len(days))),
                         **{k:replay(v) for k,v in returns.items()},
                         **{k:v[0] for k,v in out['arms'].items()}},index=days)
    main_grid = timed(s)
    for k in ['first','open']:
        data[k+'_july'] = main_grid[f'10_{k}_ten_100'][0,-len(days):]
    for k in ['first','open']:
        np.testing.assert_allclose(data[k+'_july'],data[k+'_0_0'],atol=1e-9)
    save(data,'operating')
    for k in [*returns,'keep','hold','live','first_july','open_july']:
        x = data[k].to_numpy()
        print(k,*(round(z,4) for z in [cum(x),cum(x[-18:]),dd(x)]))
    print(data.loc[data.direct>1e-8,['win10','mean10','direct','first_low','open_low']].round(4))
    print('max abs gap December',abs(data.first_july-data.first_0_0).iloc[-18:].max())

if __name__=='__main__':
    main()
