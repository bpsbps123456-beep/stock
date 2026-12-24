import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import indep as I, indep_compare as C
T,W,D,E,A=C.T,C.W,C.D,C.E,C.A
print('\n=====후속')
ent=[(I.M[t]['entry'],I.M[t]['members'],I.M[t]['ranking'][:3]) for t in I.M if I.M[t]['entry']<=I.SES[-2]]
K={'AH_K08':'PM_KST08','PM_04':'PM_04','PM_06':'PM_06','PM_08':'PM_08','PM_09':'PM_09'}
EL={};fb={k:0 for k in K}
for k,c in K.items():
    v=[]
    for e,mem,t3 in ent:
        n=I.SES[I.IX[e]+1]; v.append(np.mean([I.sell(s,e,n,c,mode='list')/I.opn(s,e)-1 for s in mem]))
        if e<='2026-12-22':
            for s in t3:
                w=(e,1080 if e>='2026-11-01' else 1140) if k=='AH_K08' else (n,int(k[3:])*60)
                fb[k]+=not np.isfinite(I.vwap(s,*w))
    EL[k]=pd.Series(v,index=T.index); d=(EL[k]-E[k]).abs(); print('EW 다음 설정창 해석',k,int((d>1e-6).sum()),d.max())
print('상위3 첫 창 무거래 거래수(366건 중)',fb)
print('12/23 D2 파일값'); print(D.loc['2026-12-23',['D2_OPEN','D2_0935','D2_1000','D2_CLOSE']].to_dict(),E.loc['2026-12-23',['D2_OPEN','D2_0935','D2_1000','D2_CLOSE']].to_dict())
print('09:30 봉 없는 매수', [(e,s) for e,m,t in ent for s in m if I.G1[(s,e)]['m'][0]!=570][:20])
cum=lambda x,a,b:(1+x.loc[a:b]).prod()-1
for c in('TR3','TR5'):
    print(c,{p:(round(100*cum(T[c],*ab),2),round(100*cum(A[c+'_same'],*ab),2)) for p,ab in C.P.items()})
TL=T.copy();WL=W.copy()
for k in K: TL[k]=D[k]; WL[k]=EL[k]
G=dict(C.G); 
G2={'익절':['TP3','TP5','TP8','TP10'],'손절':['SL3','SL5','SL8'],'결합':[c for c in T if c.startswith('TP') and '_SL' in c],'추적':['TR3','TR5','TR8']}
for lab,X,Y in(('다음 30분 창',T,W),('다음 설정 창',TL,WL)):
    print('판정',lab)
    for g,c in {**G,**G2}.items():
        r=X[c].mean(axis=1); b=X['D2_OPEN']; f=lambda a:100*(cum(r,*C.P[a])-cum(b,*C.P[a]))
        def drop(p,k):
            a=C.P[p]; x=r.loc[a[0]:a[1]]; y=b.loc[a[0]:a[1]]; i=(x-y).nlargest(k).index
            return 100*((1+x.drop(i)).prod()-(1+y.drop(i)).prod())
        sh=np.mean([cum(X[k],*C.P['H2'])>cum(b,*C.P['H2']) for k in c])
        ex=[round(100*(cum(r,*C.P[p])-cum(Y[c].mean(axis=1),*C.P[p])),1) for p in('H2','N2')] if g in G else None
        v=[round(f(p),2) for p in('H2','N2','Q3','Q4')]+[round(drop('H2',3),2),round(drop('N2',1),2),round(sh,2)]
        print(g,v,'초과',ex,'1~5 통과',[v[0]>0 and v[1]>0,v[2]>0 and v[3]>0,v[4]>0,v[5]>0,v[6]>=2/3])
