"""英文出版样式，模型层面为跨种子分数均值，不混入集成。"""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
O=Path(__file__).resolve().parent
F=O/'figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titlesize':12,'axes.titleweight':'bold','figure.dpi':130,'axes.grid':True,'axes.axisbelow':True,
    'grid.alpha':.2,'legend.frameon':False,'axes.labelcolor':'#223042','text.color':'#152a41'})
colors=['#274863','#00847c','#cb6430','#7357a0','#5490b8','#aa365a','#85a332','#515166','#b27e1b','#983f27']
names=dict(zip('ABCDEFGHIJ',['XGB Poisson','XGB global','XGB group','XGB linear','XGB dynamic',
    'MLP Poisson','MLP global','MLP joint','MLP staged','MLP frozen']))
color=dict(zip(names,colors))
def read(k):return pd.read_csv(O/(k+'.csv'))
def save(k):
    plt.tight_layout()
    plt.savefig(F/(k+'.png'),dpi=300,bbox_inches='tight')
    plt.close()
def plot():
    m=read('ablation_results').set_index('model')
    s=read('seed_metrics').query('seed>=0')
    q=read('quarterly_metrics').query('seed==0 or seed==-2')
    g=read('dispersion_by_intensity').query('seed==0 or seed==-2')
    ix=['[0, 0.25)','[0.25, 0.5)','[0.5, 1.0)','[1.0, 2.0)','[2.0, +inf)']
    labs=['<0.25','0.25–0.5','0.5–1','1–2','≥2']
    fig,ax=plt.subplots(figsize=(9,4))
    for k in 'BEGH':
        h=q[q.model==k].sort_values('group')
        ax.plot(h.group,h.alpha_mean,label=names[k],marker='o',ms=4,c=color[k])
    ax.tick_params(axis='x',rotation=45)
    ax.set(ylabel='Mean predicted alpha',title='Global and dynamic dispersion by refit quarter')
    ax.legend(ncol=2)
    save('01_quarter_alpha')
    for n,field,title,yl in [('02','alpha_mean','Dispersion by historical intensity','Predicted alpha'),
                             ('03','zero_gap','Zero-event calibration','Predicted minus observed (pp)')]:
        fig,ax=plt.subplots(figsize=(8,4.2))
        for k in 'BCDEHI':
            h=g[g.model==k].set_index('group').loc[ix]
            ax.plot(labs,h[field]*(100 if n=='03' else 1),marker='o',ms=4,c=color[k],label=names[k])
            if n=='02' and k=='E':ax.fill_between(labs,h.alpha_p10,h.alpha_p90,color=color[k],alpha=.13,label='XGB dynamic P10–P90')
        if n=='03':ax.axhline(0,c='#424c5c',lw=.9)
        ax.set(xlabel='Historical 52-week mean count',ylabel=yl,title=title)
        ax.legend(bbox_to_anchor=(1.01,1),loc='upper left')
        save(n+'_'+field)
    def scores(keys,labels,file):
        fig,axes=plt.subplots(1,2,figsize=(9,4.6),sharey=True)
        for ax,col,title in zip(axes,['mean_nll','discrete_rps'],['Predictive NLL','Discrete RPS']):
            for j,k in enumerate(keys):
                y=s[s.model==k][col]
                ax.plot([y.min(),y.max()],[j,j],lw=2,c=color.get(k,colors[4]))
                ax.scatter(m.loc[k,col],j,s=38,color=color.get(k,colors[4]))
            ax.axvline(m.loc['B',col],c=colors[1],ls='--',lw=1)
            ax.set(title=title,xlabel='Mean and seed range (lower is better)')
            ax.ticklabel_format(useOffset=False,axis='x')
            ax.tick_params(axis='x',rotation=25)
        axes[0].set_yticks(range(len(keys)),labels)
        axes[0].invert_yaxis()
        save(file)
    scores(list(names),list(names.values()),'04_scores')
    p=read('pit_histogram').query('seed>=0').groupby(['model','left']).density.mean()
    fig,axes=plt.subplots(2,2,figsize=(8,5),sharex=True,sharey=True)
    for ax,k in zip(axes.flat,'BDEH'):
        ax.bar(p[k].index+.025,p[k],width=.046,color=color[k])
        ax.axhline(1,c='#202735',ls='--',lw=.9)
        ax.set_title(names[k])
        ax.set_ylim(0,max(1.25,p.max()+.08))
    fig.supxlabel('Randomized PIT')
    fig.supylabel('Density')
    save('05_pit')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,col,t in zip(axes,['cov','score'],['Empirical coverage','Mean interval score']):
        x=[50,80,90,95]
        for k in 'ABDEH':
            ax.plot(x,[m.loc[k,col+str(i)] for i in x],marker='o',ms=4,label=names[k],c=color[k])
        ax.set(xlabel='Nominal coverage (%)',title=t,xticks=x)
    axes[0].plot(x,np.array(x)/100,c='gray',ls='--')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend()
    save('06_intervals')
    tr=read('trajectories').query("stage=='select'")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,k in zip(axes,'GH'):
        for col,style in [('train_nll','--'),('internal_nll','-')]:
            u=tr[tr.model==k].groupby('epoch')[col]
            ax.plot(u.mean(),style,c=color[k],label='Train' if style=='--' else 'Internal')
            ax.fill_between(u.mean().index,u.quantile(.1),u.quantile(.9),color=color[k],alpha=.12)
        ax.set(xlabel='Epoch (active runs)',ylabel='NLL',title=names[k])
        ax.legend()
    save('07_convergence')
    scores(['B','E0','E1','E2','E3','E4','E'],['Global','Mean','Mean + intensity','Mean + volatility',
        'Local + calendar','Add spatial','Add macro'],'08_ablation')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,col,title in zip(axes,['mean_nll','discrete_rps'],['NLL','RPS']):
        for k in 'EFGHIJ':
            h=s[s.model==k]
            ax.plot(h.seed.astype(str),h[col],marker='o',ms=4,label=names[k],color=color[k])
        ax.axhline(m.loc['B',col],ls='--',lw=1,c=color['B'],label='XGB global')
        ax.set(title=title,xlabel='Training seed')
    axes[1].legend(loc='upper left',bbox_to_anchor=(1,1))
    save('09_seeds')
if __name__=='__main__':plot()

