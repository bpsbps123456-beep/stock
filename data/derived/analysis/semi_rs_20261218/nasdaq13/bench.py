from study import D, pd, np, manifest

cache = D.parent/'cache'
manifest.verify(D/'source_manifest.json')
a = pd.read_parquet(cache/'combo/panel.parquet')
a = a[a.e.between('2026-07-01','2026-12-23')]
assert a.groupby('e').size().eq(100).all() and a.r_next.notna().all()
b = pd.read_parquet(cache/'exit/bars1m_open.parquet',filters=[('symbol','==','QQQ')])
b = b.loc[(b.t.dt.hour==9)&(b.t.dt.minute==30)].set_index(b.loc[(b.t.dt.hour==9)&(b.t.dt.minute==30)].t.dt.strftime('%Y-%m-%d')).sort_index()
y = a.groupby('e').r_next.mean().to_frame('EW')
assert list(b.index)==list(y.index)+['2026-12-24']
y['QQQ'] = b.o.shift(-1)/b.o-1
y.to_csv(D/'bench.csv',lineterminator='\n')
