"""BRIEF.md만 보고 새로 짠 독립 재계산. run.py 등은 열지 않았다."""
import json, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
R=Path(__file__).resolve().parents[2]; C=R.parent/'cache'/'exit'; OUT=R/'results'/'verify'; OUT.mkdir(parents=True,exist_ok=True)
M=json.load(open(R/'results/members_h2.json',encoding='utf-8'))
def load(f):
    d=pd.read_parquet(C/f); d['d']=d.t.dt.strftime('%Y-%m-%d'); d['m']=d.t.dt.hour*60+d.t.dt.minute; return d
o1=load('bars1m_open.parquet'); b5=load('bars5m_ext.parquet'); pk=load('bars1m_pick.parquet')
o1=o1[(o1.m>=570)]; pk=pk[pk.m>=570]
SES=sorted(o1.d.unique()); IX={d:i for i,d in enumerate(SES)}
HALF={'2026-11-27':780,'2026-12-24':780}
CL=lambda d:HALF.get(d,960)
def groups(df,cols):
    out={}
    for k,g in df.groupby(['symbol','d'],sort=False):
        out[(str(k[0]),k[1])]={c:g[c].to_numpy() for c in cols}
    return out
G1=groups(o1.sort_values('t'),['m','o','c','v','vw']); G5=groups(b5.sort_values('t'),['m','c','v','vw']); GP=groups(pk.sort_values('t'),['m','o','h','l','c'])
def opn(s,d):
    g=G1.get((s,d))
    if g is None: return np.nan
    i=np.where((g['m']>=570)&(g['m']<600))[0]
    return g['o'][i[0]] if len(i) else np.nan
flags=[]
def px(s,d,h,one=False):
    """정규장 시각 h(분) 직전 봉 종가. one=1분봉(10:00까지), 아니면 5분봉."""
    if not one: h=min(h,CL(d))
    g=(G1 if one else G5).get((s,d))
    if g is not None:
        i=np.where((g['m']>=570)&(g['m']<h))[0]
        if len(i): return g['c'][i[-1]]
    g=G5.get((s,d))   # 정규장 봉이 없으면 그날 5분봉 중 그 전 마지막
    if g is not None:
        i=np.where(g['m']+5<=h)[0]
        if len(i): flags.append(('fallback',s,d,h)); return g['c'][i[-1]]
    flags.append(('none',s,d,h)); return np.nan
def vwap(s,d,m):
    g=G5.get((s,d))
    if g is None: return np.nan
    i=(g['m']>=m)&(g['m']<m+30); v=g['v'][i].sum()
    return float((g['vw'][i]*g['v'][i]).sum()/v) if v>0 else np.nan
def isdst(d): return d<'2026-11-01'
def ext(s,e,n,start,mode='half'):
    """start=('N',분) 산 날 밤 또는 ('P',분) 다음 날 프리장. mode half=다음 30분 창, list=다음 설정 창"""
    w=[]
    if start[0]=='N': w+=[(e,m) for m in range(start[1],1200,30)]; w+=[(n,m) for m in range(240,570,30)]
    else: w+=[(n,m) for m in range(start[1],570,30)]
    if mode=='list': 
        L=[(n,m) for m in (240,360,480,540)]
        w=[w[0]]+[x for x in L if x>w[0]]
    for k,(d,m) in enumerate(w):
        p=vwap(s,d,m)
        if np.isfinite(p):
            if k: flags.append(('nextwin',s,e,start))
            return p
    flags.append(('toopen',s,e,start)); return opn(s,n)
TIMES=['D0_0935','D0_0945','D0_1000','D0_1030','D0_1100','D0_1200','D0_1400','D0_CLOSE','PM_KST08','PM_04','PM_06','PM_08','PM_09','OPEN1','D1_0935','D1_0945','D1_1000','D1_1030','D1_1100','D1_CLOSE']
def sell(s,e,n,k,nightfix=False,mode='half'):
    if k=='OPEN1': return opn(s,n)
    a,b=k.split('_')
    if a=='PM':
        if b=='KST08': return ext(s,e,n,('N',1080 if (nightfix or not isdst(e)) else 1140),mode)
        return ext(s,e,n,('P',int(b)*60),mode)
    d=e if a=='D0' else n
    h=960 if b=='CLOSE' else int(b[:2])*60+int(b[2:])
    return px(s,d,h,one=h<=600)
def main():
    ent=[(M[t]['entry'],M[t]['ranking'][:3],M[t]['members']) for t in M if M[t]['entry']<=SES[-2]]
    # 결정 다음 세션 확인
    for t in M:
        if t in IX: assert IX[M[t]['entry']]==IX[t]+1
    top=[];ew=[];orders=[];notes={'miss':[]}
    # 시가→시가
    def leg(names,d):
        n=SES[IX[d]+1]; return np.array([opn(s,n)/opn(s,d)-1 for s in names])
    alt=[]
    for j,(e,t3,mem) in enumerate(ent):
        n=SES[IX[e]+1]
        P0={s:opn(s,e) for s in set(mem)|set(t3)}
        rt={'e':e};rw={'e':e};ra={'e':e}
        for k in TIMES:
            if n=='2026-12-24' and k.startswith('D1_'): rt[k]=rw[k]=np.nan; continue
            r={s:sell(s,e,n,k)/P0[s]-1 for s in P0}
            bad=[s for s in r if not np.isfinite(r[s])]
            if bad: notes['miss'].append((e,k,bad))
            rt[k]=np.mean([r[s] for s in t3]); rw[k]=np.nanmean([r[s] for s in mem])
            if k.startswith('PM'):
                ra['L_'+k]=np.mean([sell(s,e,n,k,mode='list')/P0[s]-1 for s in t3])
                if k=='PM_KST08': ra['ET18']=np.mean([sell(s,e,n,k,nightfix=True)/P0[s]-1 for s in t3]); ra['ET18_ew']=np.nanmean([sell(s,e,n,k,nightfix=True)/P0[s]-1 for s in mem])
        for h in (2,3,5):
            bs=[leg(ent[i][1],e).mean() for i in range(max(0,j-h+1),j+1)]
            bw=[np.nanmean(leg(ent[i][2],e)) for i in range(max(0,j-h+1),j+1)]
            rt[f'H{h}']=np.mean(bs); rw[f'H{h}']=np.mean(bw); ra[f'H{h}_cash']=np.sum(bs)/h; ra[f'H{h}_cash_ew']=np.sum(bw)/h
        # 걸어 두는 주문
        acc={}
        acc2={}
        for s in t3:
            g=GP.get((s,e)); p=P0[s]; nx=opn(s,n)
            i=np.where(g['m']<CL(e))[0]; m,o,hh,l=[g[c][i] for c in 'mohl']
            def run(tp=None,sl=None):
                T=p*(1+tp/100) if tp else np.inf; S=p*(1-sl/100) if sl else -np.inf
                for a in range(len(o)):
                    if l[a]<=S: return min(o[a],S)
                    if hh[a]>=T: return T
                return nx
            def trail(x,same):
                pkx=p
                for a in range(len(o)):
                    if same: pkx=max(pkx,hh[a])
                    S=pkx*(1-x/100)
                    if l[a]<=S: return min(o[a],S)
                    pkx=max(pkx,hh[a])
                return nx
            for tp in (3,5,8,10):
                acc.setdefault(f'TP{tp}',[]).append(run(tp)/p-1)
                for sl in (3,5,8): acc.setdefault(f'TP{tp}_SL{sl}',[]).append(run(tp,sl)/p-1)
            for sl in (3,5,8):
                acc.setdefault(f'SL{sl}',[]).append(run(None,sl)/p-1)
                acc.setdefault(f'TR{sl}',[]).append(trail(sl,False)/p-1); acc2.setdefault(f'TR{sl}_same',[]).append(trail(sl,True)/p-1)
        for k,v in acc.items(): rt[k]=np.mean(v)
        for k,v in acc2.items(): ra[k]=np.mean(v)
        # 갭
        gp=[]
        for s in t3:
            pc=px(s,SES[IX[e]-1],960) if IX[e]>0 else np.nan
            gp.append(P0[s]/pc-1)
        gp=np.array(gp); b=np.array([opn(s,n)/P0[s]-1 for s in t3])
        if not np.isfinite(gp).all(): notes['miss'].append((e,'gap',t3))
        for nm,mk in {'GAP_UP3':gp>=.03,'GAP_UP5':gp>=.05,'GAP_DN3':gp<=-.03,'GAP_DN5':gp<=-.05}.items(): rt[nm]=np.where(mk,0,b).mean()
        top.append(rt);ew.append(rw);alt.append(ra)
    T,W,A=[pd.DataFrame(x).set_index('e') for x in (top,ew,alt)]
    T.to_json(OUT/'indep_top3.json',orient='split',double_precision=15); W.to_json(OUT/'indep_ew.json',orient='split',double_precision=15); A.to_json(OUT/'indep_alt.json',orient='split',double_precision=15)
    print(T.shape,W.shape,T.columns.tolist())
    c=pd.Series([(f[0],str(f[3])) for f in flags]).value_counts(); print(c.to_string()); print([f for f in flags if f[0] in('none','fallback')][:30]); print(notes)
    for nm,(a,b) in {'H2':('2026-07-01','2026-12-22'),'N2':('2026-11-02','2026-12-22'),'Q3':('2026-07-01','2026-09-30'),'Q4':('2026-10-01','2026-12-22')}.items():
        x=T.loc[a:b]; y=W.loc[a:b]; print(nm,len(x)); print(pd.DataFrame({'top':(1+x).prod()-1,'ew':(1+y).prod()-1}).mul(100).round(3).T.to_string())
if __name__=='__main__': main()
