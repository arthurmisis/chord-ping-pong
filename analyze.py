import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import os,json
os.chdir(Path(__file__).resolve().parent)
cfg=json.loads(Path('config.json').read_text('utf-8-sig'))
dt=cfg['step_s']
mid=cfg['seconds']//2
d=pd.read_csv('lookups.csv.gz')
m=pd.read_csv('maintenance.csv')
cols='scenario seed t id key source owner'.split()
assert d.iloc[::2][cols].reset_index(drop=True).equals(d.iloc[1::2][cols].reset_index(drop=True))
keys=['scenario','alg']
assert d.groupby(keys+['seed']).size().eq(cfg['requests']).all()
def stats(k):
    g=d[d.ok==1].groupby(k)[['hops','ms','messages']]
    a=g.mean().join(g.std().add_suffix('_sd')).join(g.quantile(.95).add_suffix('_95'))
    a['success']=100*d.groupby(k).ok.mean()
    b=m.groupby(k)
    a['slots']=b.slots.mean()
    a['rate']=60*b.service.sum()/(dt*b.live.sum())
    return a
s=stats(keys)
w=stats(keys+['t'])
s.to_csv('summary.csv')
w.to_csv('windows.csv')
print(s.round(3).to_string())
rec=[]
for (sc,alg,seed),g in d[d.scenario.isin(['mass','pulse'])].groupby(keys+['seed']):
    base=100*g[g.t.between(mid-60,mid-1)].ok.mean()
    v=100*g[g.t>=mid].groupby('t').ok.mean()
    good=v>=base-2
    r=good[good & good.shift(-1,fill_value=False)].index
    rec.append([sc,alg,seed,base,v.iloc[0],r[0]-mid if len(r) else np.nan])
r=pd.DataFrame(rec,columns=keys+['seed','baseline','first','seconds'])
r.to_csv('recovery.csv',index=False)
print(r.round(2))
colors=['#1165a1','#c15121']
algs=['Chord','Ping-pong']
names=['Без отказов','Смена узлов','Массовый уход']
scs=['stable','churn','mass']
metrics=dict(hops='Переходы',ms='Задержка, мс',messages='Сообщения',success='Успех, %',slots='Записи',rate='Служебные / узел / мин')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
def save(f,name):
    f.tight_layout(pad=1.2)
    f.savefig(name+'.png',dpi=180)
    plt.close(f)
for sc in scs+['total']:
    f,ax=plt.subplots(2,3,figsize=(10,5.1))
    for a,(col,title) in zip(ax.flat,metrics.items()):
        a.set_title(title)
        a.grid(axis='y',alpha=.2)
        a.set_axisbelow(True)
        for i,alg in enumerate(algs):
            if sc=='total':
                vals=[s.loc[(z,alg),col] for z in scs]
                a.bar(np.arange(3)+.19*(2*i-1),vals,.37,color=colors[i])
                a.set_xticks(range(3),['I','II','III'])
            else:
                v=w.loc[(sc,alg),col]
                a.plot(v.index,v,color=colors[i],lw=1.25)
                a.set_xticks([0,150,300,450,600])
                if col in ['hops','ms','messages']:a.set_yscale('log')
                if sc=='mass':a.axvline(mid,color='grey',ls=':',lw=.8)
        if sc!='total' and col=='success' and sc=='stable':a.set_ylim(95,101)
    save(f,sc)
f,ax=plt.subplots(3,2,figsize=(9,7))
for j,sc in enumerate(scs):
    for i,alg in enumerate(algs):
        a=ax[j,i]
        v=d[(d.scenario==sc)&(d.alg==alg)&(d.ok==1)].hops
        a.hist(v,bins=np.arange(-.5,15) if not i else np.arange(0,1101,50),weights=np.ones(len(v))*100/len(v),color=colors[i],rwidth=.9)
        a.set_title(names[j]+'  /  '+alg)
        a.set_ylabel('% поисков')
        a.set_xlabel('Переходы')
save(f,'hist')
f,ax=plt.subplots(2,2,figsize=(9,5))
for j,sc in enumerate(['mass','pulse']):
    for i,alg in enumerate(algs):
        v=w.loc[(sc,alg),'success'].loc[mid-30:mid+60]
        ax[j,0].plot(v.index-mid,v,color=colors[i],marker='.',ls=['-','--'][i])
        z=r[(r.scenario==sc)&(r.alg==alg)]
        bars=ax[j,1].bar(np.arange(3)+.19*(2*i-1),z.seconds,.36,color=colors[i])
        ax[j,1].bar_label(bars)
    ax[j,0].axvline(0,color='grey',ls=':')
    ax[j,0].set_title(['Уход 84 узлов','Уход на фоне смены узлов'][j]+' · успех, %')
    ax[j,0].set_xlabel('Секунды относительно ухода')
    ax[j,1].set_xticks(range(3),z.seed)
    ax[j,1].set_ylim(0,19)
    ax[j,1].set_title('Восстановление по запускам, с')
save(f,'repair')
