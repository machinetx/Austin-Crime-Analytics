from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':10,'axes.titleweight':'bold','axes.titlepad':10,'legend.fontsize':8,'figure.facecolor':'#fafbfc','axes.prop_cycle':plt.cycler(color=['#066b71','#daa039','#3a5798','#c64840','#774197','#536067'])})
def sheet(title,n=4):
    global fig,axes
    fig,axes=plt.subplots((n+1)//2,2,figsize=(13,4.15*((n+1)//2)),layout='constrained')
    axes=axes.ravel();fig.suptitle(title,fontsize=16,weight='bold',color='#17364d')
def finish(file,spec):
    for ax,(title,x,y) in zip(axes,spec):
        ax.set(title=title,xlabel=x,ylabel=y)
        if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False)
    for ax in axes[len(spec):]:ax.remove()
    fig.savefig(G/(file+'.png'),dpi=160);plt.close(fig)
labels={'mse_corrected':'MLP-MSE corrected','mse_legacy':'MLP-MSE legacy','poisson':'Poisson','poisson_corrected':'MLP-Poisson','xgboost':'XGBoost'}
y,m=data();s=read('distribution_summary');tail=read('tail')
sheet('Austin  |  Weekly incident counts, 2017–2019',6)
a,b,c,d,e,f=axes
v=y.value_counts().sort_index();a.bar(v.index[:15],v.values[:15]/len(y));b.scatter(v.index,v.values,s=14);b.set_yscale('log')
h=s[s.dim=='geoid'];c.scatter(h['mean'],h.variance,s=10,alpha=.45);c.plot([.01,25],[.01,25],'k--',label='Poisson');c.set(xscale='log',yscale='log')
h=s[s.dim=='intensity'].sort_values('mean');d.barh(h.group,h.zero)
h=tail[tail.model=='mse_corrected']
for col in ['mean_share','variance_share','sse_share']:e.plot(h.threshold,h[col],label=col.replace('_',' '))
e.set_xscale('log')
h=read('dispersion_diagnostics').query("dim=='q10' and model=='poisson'")
f.plot(h.predicted,h.variance,'o-',label='Observed');f.plot(h.predicted,h.expected_variance,'o-',label='Poisson mixture')
finish('distribution',[('Crime count distribution (0–14)','Incidents','Share'),('Log-scale count distribution','Incidents','Observations'),('Mean–variance by CBG','Mean','Variance'),('Zero proportion by historical intensity','Share','Prior 52-week mean'),('Tail contribution: MLP-MSE corrected','Minimum count','Share'),('Conditional variance by decile','Mean prediction','Variance')])
sheet('Out-of-sample calibration  |  603 block groups')
a,b,c,d=axes
h=read('calibration_bins')
c.plot(y.groupby(level=0).sum(),color='black',label='Actual',lw=1)
for name,g in h[h.dim=='q20'].groupby('model'):
    for ax,k in [(a,'observed'),(b,'gap')]:ax.plot(g.predicted,g[k],'.-',label=labels[name])
    t=m[name].groupby(level=0).sum()
    c.plot(t,label=labels[name],lw=1)
    d.plot((m[name]-y).groupby(level=0).sum().cumsum(),label=labels[name])
a.plot([0,6],[0,6],'k--');b.axhline(0,color='black',ls='--')
for ax in [c,d]:ax.tick_params(axis='x',rotation=25)
finish('calibration',[('Calibration curve','Mean prediction','Mean actual'),('Calibration residual curve','Mean prediction','Actual minus predicted'),('Weekly predicted vs actual','Week','Count'),('Cumulative prediction bias','Week','Cumulative predicted minus actual')])
sheet('Error attribution  |  Retrospective outcome groups',6)
z=read('error_decomposition')
for ax,key,dim in zip(axes,['mae_part','bias_part','mae','mse_part','bias_part'],['actual','actual','binary','actual','intensity']):
    h=z[z.dim==dim]
    for j,(name,g) in enumerate(h[h.model.isin(['mse_corrected','poisson_corrected','xgboost'])].groupby('model')):
        ax.bar(np.arange(len(g))+(j-1)*.26,g[key],width=.25,label=labels[name])
    ax.set_xticks(np.arange(len(g)),g.group if dim!='binary' else ['Zero','Positive'],rotation=25 if dim=='intensity' else 0)
q=np.linspace(.01,.999,100)
for name in m:axes[-1].plot(q,m[name].quantile(q),label=labels[name])
finish('errors',[('Error contribution by actual count','Actual','MAE contribution'),('Bias decomposition','Actual','Bias contribution'),('Zero vs nonzero errors','Actual','MAE'),('Tail error contribution','Actual','MSE contribution'),('Bias by historical intensity','Prior 52-week mean','Bias contribution'),('Model prediction quantiles','Quantile','Predicted count')])
sheet('Reporting delay  |  Observed reports through June 2024')
a,b,c,d=axes
ev=pd.read_parquet(R/'events.parquet').query("week_start >= '2017-01-02' and not negative")
for name,g in ev.groupby('crime'):
    t=g.delay.value_counts().sort_index().cumsum()/len(g)
    a.step(t.index,t,where='post',label=name)
    b.step(t.index[:-1],1-t.values[:-1],where='post',label=name)
    x=np.array([0,1,3,7,30,90,180,365]);c.plot(np.arange(len(x)),[g.delay.le(i).mean() for i in x],'o-',label=name);c.set_xticks(np.arange(len(x)),x)
    h=g.groupby(g.week_start.dt.year).delay.apply(lambda s:s.le(7).mean())
    d.plot(h,'o-',label=name);d.set_xticks(h.index)
a.set_xscale('symlog');b.set(xscale='symlog',yscale='log')
finish('delay',[('Reporting delay ECDF','Days','Cumulative fraction'),('Reporting delay survival','Days','Fraction outstanding'),('Completeness by crime type','Days','Reported fraction'),('Reporting delay drift by year','Forecast year','Reported within seven days')])
if (R/'solver_benchmark.csv').exists():
    sheet('Poisson calibration  |  Matched frequency weights',6)
    for name,h in read('solver_benchmark').groupby('solver'):
        for ax,k in zip(axes,['total','throughput','error','reference_speedup','iterations','numpy_speedup']):
            vals=h[k].clip(lower=1e-16) if k=='error' else h[k]
            ax.plot(h['size'],vals,'o-',label=name)
            ax.set_xscale('log')
            if k!='iterations':ax.set_yscale('log')
    finish('benchmark',[(a,'Batch size',b) for a,b in [('Runtime vs batch size','Median seconds'),('Throughput vs batch size','Fits per second'),('Coefficient error vs reference*','Max absolute error (floor 1e-16)'),('Speedup vs statsmodels (matched only)','Factor'),('Convergence iterations','Mean iterations'),('Speedup vs NumPy','Factor')]])

