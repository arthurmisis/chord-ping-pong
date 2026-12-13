"""Discrete snapshot simulator. No access to the Internet is required."""
import numpy as np, json, csv, gzip
from pathlib import Path
from bisect import bisect_left
from random import Random
from itertools import chain
import os
os.chdir(Path(__file__).resolve().parent)
c=json.loads(Path('config.json').read_text('utf-8-sig'))
n,B,Q,T,dt,R,k=[c[i] for i in ('nodes','bits','requests','seconds','step_s','refresh_s','backups_including_primary')]
M=2**B
F=round(c['failure_fraction']*n)
def simulate(seed,scenario,out):
    base=Random(seed)
    ids=np.array(sorted(base.sample(range(M),n)))
    offsets=2**np.arange(B)
    targets=(ids[:,None]+offsets)%M
    phase=np.array([base.randrange(R//dt) for _ in ids])
    rng=Random(seed+10000)
    dynamic=scenario in ('churn','pulse')
    pool=list(range(n))
    if dynamic:
        pool=sorted(set(pool)-set(rng.sample(pool,F)))
    active=[i in pool for i in range(n)]
    succ=[None]*n
    fingers=[None]*n
    pos=0
    # Uniform load, common keys and ranks of sources for all protocols.
    queries=[(base.random(),base.randrange(M)) for _ in range(Q)]
    for t in range(0,T,dt):
        joined=[]
        if dynamic and t:
            offline=[i for i in range(n) if not active[i]]
            joined=rng.sample(offline,c['swaps'])
            for i in rng.sample(pool,c['swaps']): active[i]=False
            for i in joined: active[i]=True
            pool=[i for i in range(n) if active[i]]
        if scenario in ('mass','pulse') and t==T//2:
            for i in Random(seed+20000).sample(pool,F):active[i]=False
            pool=[i for i in pool if active[i]]
        a=np.array(pool)
        live=ids[a]
        L=len(a)
        # Exact snapshot repair for each scheduled node, ideal directory.
        upd=a if not t else np.union1d(a[phase[a]==t//dt%(R//dt)],np.array(joined,dtype=int))
        su=a[(np.searchsorted(a,upd)[:,None]+1+np.arange(k))%L]
        fi=a[np.searchsorted(live,targets[upd])%L]
        for i,s,f in zip(upd,su.tolist(),fi.tolist()):
            succ[i]=s
            fingers[i]=sorted(set(f)-{int(i)},key=lambda j:(j-i)%n,reverse=True)
        for alg,slots in [('Chord',B+k),('Ping-pong',k)]:
            # One request and one reply per refreshed slot, excluding bootstrap.
            cost=(2*slots*len(upd) if t else 0)
            out.writerow([scenario,seed,t,alg,L,slots,cost])
        end=Q*(t+dt)//T
        for j in range(pos,end):
            u,key=queries[j]
            source=pool[int(u*L)]
            owner=pool[bisect_left(live,key)%L]
            for alg in ('Chord','Ping-pong'):
                x=source
                hops=messages=0
                ms=0.
                while x!=owner and ms<c['timeout_ms']:
                    gap=(key-int(ids[x]))%M
                    if alg=='Chord':
                        # Closest preceding finger. Ignore duplicates in fallback.
                        opts=chain((y for y in fingers[x] if 0<(int(ids[y])-int(ids[x]))%M<gap),succ[x])
                        tried=set()
                    else:opts=succ[x]
                    for y in opts:
                        if alg=='Chord':
                            if y in tried:continue
                            tried.add(y)
                        messages+=1
                        if active[y]:
                            # Symmetric link RTT, deterministic for both methods.
                            ms+=1.5+((x+y)*31+abs(x-y)*17+seed)%101/100
                            messages+=1
                            hops+=1
                            if (int(ids[y])-int(ids[x]))%M>=gap and y!=owner:
                                # Stale successor crossed the key, incorrect result.
                                x=-1
                            else:x=y
                            break
                        ms+=c['wait_ms']
                    else:break
                    if x<0:break
                ok=int(x==owner and ms<=c['timeout_ms'])
                yield [scenario,seed,t,alg,j,key,source,owner,ok,hops,round(min(ms,c['timeout_ms']),2),messages]
        pos=end
if __name__=='__main__':
    with open('maintenance.csv','w',newline='') as m,gzip.open('lookups.csv.gz','wt',newline='') as f:
        out=csv.writer(m)
        out.writerow('scenario seed t alg live slots service'.split())
        rows=csv.writer(f)
        rows.writerow('scenario seed t alg id key source owner ok hops ms messages'.split())
        for s in ['stable','churn','mass','pulse']:
            for seed in c['seeds']:
                rows.writerows(simulate(seed,s,out))
                print(s,seed,flush=True)
