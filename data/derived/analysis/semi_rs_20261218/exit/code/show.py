import json,sys
S=json.load(open('results/summary.json',encoding='utf-8'))
f=lambda x: 'None' if x is None else f'{x:+.2f}'
def tab(T):
    print(f"{'설정':<16}"+''.join(f"{w:>44}" for w in ('H2','N2'))+"   Q3Δ   Q4Δ")
    for k,z in T.items():
        s=f"{k:<14}"
        for w in ('H2','N2'):
            v=z[w]; s+=f" {v['cum']*100:+7.1f} Δ{v['delta_pp']:+6.1f} w3{v['delta_wo3_pp']:+6.1f} t{f(v['nw_t'])} P{v['boot_p']:.2f} ex{v['excess_pp']:+6.1f} sd{v['sd']*100:.1f}|"
        print(s, f"{z['Q3']['delta_pp']:+6.1f} {z['Q4']['delta_pp']:+6.1f}")
tab(S['settings']); print(); tab(S['blocks']); print()
for k,v in S['judge'].items(): print(k,v)
print(json.dumps(S['forward'],ensure_ascii=False,indent=0)[:3500]); print(S['overfit']); print(json.dumps(S['sample'],indent=0)); 
for r in S['recent_trades']: print({k:(round(v*100,2) if isinstance(v,float) else v) for k,v in r.items()})
