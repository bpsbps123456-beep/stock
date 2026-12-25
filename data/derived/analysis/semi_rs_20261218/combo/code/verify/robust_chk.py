from robust_base import *
days, A, S, met = load()
print(len(days), {k: int(v.sum()) for k, v in S.items()})
for k in A:
    v = A[k]
    if getattr(v,"ndim",0) > 1 and v.dtype.kind == "f": print(k, v.shape, 'nan', int(np.isnan(v.astype(float)).sum()), 'nan top3', int(np.isnan(v[:, :3].astype(float)).sum()))
i,j=np.where(np.isnan(A['C1'][:,:,29])); print('분봉 없음',days[i],j+1,A['ticker'][i,j],A['r_1000'][i,j],A['r_next'][i,j],A['x'][i,j])
print('r_1000 vs 1m', np.nanmax(abs(A['r_1000']-A['C1'][:,:,29])), 'vs 5m', np.nanmax(abs(A['r_1000']-A['R5'][:,:,5])), 'daily close vs last5m', np.nanmax(abs(A['r_dclose']-A['R5'][:,:,-1])))
print('ret1 vs daily', np.nanmax(abs(A['x']-A['rc'])))
w = pd.read_parquet(os.path.join(F,'cache/combo/wide.parquet')); p = pd.read_parquet(os.path.join(F,'cache/combo/panel.parquet')); p['x']=np.expm1(p.ret1)
z = p[(p.e>='2026-07-01')&(p['rank']<=3)].merge(w,on=['e','ticker'],how='left',suffixes=('','_w'))
z['dx']=(z.x-z.ret1_w).abs(); z['dr']=(z.r_next-z.r_next_w).abs()
print('야후 대조 겹침',z.dx.notna().sum(),'전날수익 차>0.5%p',(z.dx>.005).sum(),'다음시가 차>0.5%p',(z.dr>.005).sum(),z.dr.max())
print(z[(z.dx>.005)|(z.dr>.01)][['e','ticker','x','ret1_w','r_next','r_next_w']].to_string())
x=np.nan_to_num(A['x'][:,:3]); rn=np.nan_to_num(A['r_next'][:,:3]); r10=np.nan_to_num(A['r_1000'][:,:3])
e=np.mean([x>=h for h in TH],0); T1=(e*r10+(1-e)*rn).mean(1); base=rn.mean(1); T3=A['on3']*T1+(1-A['on3'])*base; S1=((1-e)*rn).mean(1)
for n,v in dict(tab=base,T1=T1,T3=T3,S1c=S1).items(): print(n,{k:round(cum(v[s]),1) for k,s in S.items()})
import hashlib,json
fr=json.load(open(os.path.join(B,'freeze.json'),encoding='utf-8'))
for f in ('BRIEF.md','BRIEF_add.md','code/features.py','code/wide_panel.py','code/rates.py'):
    h=hashlib.sha256(open(os.path.join(B,f),'rb').read()).hexdigest(); print(f, h==fr.get(f), h==fr['add'].get(f))
