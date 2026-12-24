import pandas as pd, numpy as np, json
from pathlib import Path
R=Path(__file__).resolve().parents[2]; V=R/'results/verify'
rd=lambda f:pd.read_json(V/f,orient='split',convert_dates=False,convert_axes=False,precise_float=True)
T,W,A=rd('indep_top3.json'),rd('indep_ew.json'),rd('indep_alt.json')
D=pd.read_csv(R/'results/daily.csv',index_col=0); E=pd.read_csv(R/'results/daily_ew.csv',index_col=0)
def mp(c):
    if c=='OPEN1': return 'D2_OPEN'
    if c=='PM_KST08': return 'AH_K08'
    if c.startswith('D0_'): return 'D1_'+c[3:]
    if c.startswith('D1_'): return 'D2_'+c[3:]
    if c in('H2','H3','H5'): return 'H_'+c[1]
    if c.startswith('GAP'): return c.replace('UP','up').replace('DN','dn')
    return c
T=T.rename(columns=mp); W=W.rename(columns=mp)
out={}
for nm,x,y in (('top3',T,D),('ew',W,E)):
    for lab,end in (('~12/22','2026-12-22'),('~12/23','2026-12-23')):
        a=x.loc[:end]; b=y.loc[:end,a.columns]; assert list(a.index)==list(b.index)
        d=(a-b).abs(); na=(a.isna()!=b.isna())
        r={'cells':int(d.size),'gt1e-6':int((d>1e-6).sum().sum()),'max':float(d.max().max()),'nan_mismatch':int(na.sum().sum()),
           'by':{c:[int((d[c]>1e-6).sum()),float(d[c].max()),str(d[c].idxmax()) if d[c].notna().any() else None] for c in d if (d[c]>1e-6).any() or na[c].any()}}
        out[f'{nm} {lab}']=r; print(nm,lab,{k:v for k,v in r.items() if k!='by'}); 
        for k,v in r['by'].items(): print('   ',k,v)
print('대안 해석과 비교')
AL={'L_PM_KST08':'AH_K08','ET18':'AH_K08','L_PM_04':'PM_04','L_PM_06':'PM_06','L_PM_08':'PM_08','L_PM_09':'PM_09','H2_cash':'H_2','H3_cash':'H_3','H5_cash':'H_5','TR3_same':'TR3','TR5_same':'TR5','TR8_same':'TR8'}
for k,c in AL.items():
    d=(A[k]-D[c]).abs(); print(k,c,int((d>1e-6).sum()),d.max(),d.idxmax())
for h in '235':
    d=(A[f'H{h}_cash_ew']-E[f'H_{h}']).abs(); print('ew cash',h,int((d>1e-6).sum()),d.max())
d=(A['ET18_ew']-E['AH_K08']).abs(); print('ew ET18',int((d>1e-6).sum()),d.max())
G={'A':['D1_0935','D1_0945','D1_1000'],'C':['AH_K08','PM_04','PM_06','PM_08','PM_09'],'D':['D2_0935','D2_0945','D2_1000'],'F':['H_2','H_3','H_5']}
gn={'A':'A 산 날 초반','C':'C 밤·프리장','D':'D 다음 날 초반','F':'F 더 들고 가기'}
for g,c in G.items():
    T[g]=T[c].mean(axis=1); W[g]=W[c].mean(axis=1); print(g,'묶음 차이',(T[g]-D[gn[g]]).abs().loc[:'2026-12-22'].max(),(W[g]-E[gn[g]]).abs().loc[:'2026-12-22'].max())
P={'H2':('2026-07-01','2026-12-22'),'N2':('2026-11-02','2026-12-22'),'Q3':('2026-07-01','2026-09-30'),'Q4':('2026-10-01','2026-12-22')}
tab={}
for p,(a,b) in P.items():
    cum=lambda x:(1+x.loc[a:b]).prod()-1
    for lab,fr,fc in (('mine',T,W),('file',D,E)):
        for c in ['D2_OPEN','D1_0935','D1_1000','D2_0935','D2_1000','PM_06','PM_08','A','C','D','F']:
            cc=c if lab=='mine' else gn.get(c,c)
            t=cum(fr[cc]); w=cum(fc[cc]); tab[f'{p}|{lab}|{c}']=[round(100*v,3) for v in (t,t-cum(fr['D2_OPEN']),w,t-w)]
print('누적, Δ, EW, 초과')
for k,v in tab.items(): print(k,v)
out['table']=tab; json.dump(out,open(V/'indep_compare.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
