"""extract.py의 자료를 먼저 대조하고 보조 입력을 생성한다."""
from extract import *

panel = pd.read_parquet(raw[0]).query("e >= '2026-07-01' and rank <= 3").sort_values(['e','rank'])
np.testing.assert_array_equal(panel.ticker, x.ticker)
z = panel[['e','ticker','sd20']].copy()
z['m1'] = p[0].to_numpy()/o-1
print(z.isna().sum())
save(z,'risk.csv')
minutes = 60_000_000_000
tr = tape.available
rows = []
for d in DAYS:
    op = pd.Timestamp(d+' 09:30',tz='America/New_York').value
    early = early_cut(d).value
    row = dict(day=d)
    for name,at in [('first',START[d]),('pm',pd.Timestamp(d+' 17:00',tz='Asia/Seoul').value),
                    ('open',op),('five',op+5*minutes),('ten',op+10*minutes),('twenty',op+20*minutes),('tab',early)]:
        i = tr[np.searchsorted(tape.t[tr],at)]
        j = tr[np.searchsorted(tape.t[tr],tape.t[i]+minutes)]
        assert tape.t[j] < op+35*minutes and tape.t[i]>=at
        row[name+'_t'],row[name],row[name+'_1'] = tape.t[i],tape.o[i],tape.o[j]
    rows.append(row)
a = pd.DataFrame(rows)
print('first changes',sum(a.first_t.to_numpy()!=marks.first_t.to_numpy()[:-1]))
assert (a.five_t<a.ten_t).all()
save(a,'sessions.csv')
