from base11 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
F=O/'figures';F.mkdir(exist_ok=True)
C=['#224568','#007e73','#db672b','#78579d','#a93754','#539abc']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
    'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'axes.prop_cycle':plt.cycler(color=C),
    'text.color':'#192e40','axes.labelcolor':'#233a4e','legend.frameon':False})
def savefig(name):
    plt.tight_layout()
    plt.savefig(F/(name+'.png'),dpi=260,bbox_inches='tight')
    plt.close()
def plot():
    z=events();z=mature(z[z.w>=val],180)
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.7))
    for name,g in z.groupby('crime'):
        days=np.arange(0,31)
        ax.plot(days,[np.mean(g.delay<=k) for k in days],label=name)
    ax.legend(fontsize=9)
    ax.set(title='Delay by offense',xlabel='Days from occurrence',ylabel='Share of 180-day target')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    v=read('truncation_audit').groupby('weeks_back').mean(numeric_only=True)
    b.plot(v.index.astype(str),v.apparent_same,'o-',label='Visible only')
    b.plot(v.index.astype(str),v.final_same,'s--',label='Mature reference')
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set(title='Right truncation',xlabel='Weeks before fit',ylabel='Same-day share')
    b.legend()
    savefig('01_delays')
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.7))
    u=read('batch_patterns').query("dimension=='weekday'")
    for field in ['occurred','reported','delayed']:
        ax.plot(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],u[field],marker='o',label=field.title())
    ax.set(title='Occurrence and reporting calendars',ylabel='Mean daily count')
    ax.legend(fontsize=8)
    u=read('conditional_dispersion')
    b.errorbar(u.day.astype(str),u.ratio,yerr=[u.ratio-u.lower,u.upper-u.ratio],fmt='o-',capsize=3,label='D1 residual ratio')
    b.plot(u.day.astype(str),read('matched_variance').ratio,'s--',label='Matched variance ratio')
    b.axhline(1,c='gray',ls=':')
    b.set(title='Dispersion vs. binomial reference',xlabel='Development day',ylabel='Ratio')
    b.legend(fontsize=8)
    savefig('02_reporting')
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,4))
    u=read('development_triangle')
    u=u[(u.type=='Theft')&(u.weekday==0)]
    im=ax.imshow(u[[str(k) for k in range(187)]].values,aspect='auto',cmap='viridis',interpolation='none')
    fig.colorbar(im,ax=ax,label='Cumulative reports')
    ax.set(title='Monday theft cohorts, 2019 Q4 fit',xlabel='Development day',ylabel='Occurrence week index')
    s=np.load(O/'snapshots/180_2019Q4.npz')
    for k in ['D0','D1','D2','D3']:
        b.plot(range(15),s[k][2,0,6,:15],marker='.',label=k)
    b.set(title='Sunday theft, intensity 0.5–1',xlabel='Development day',ylabel='Cumulative probability')
    b.legend()
    savefig('03_triangle')
    sim=read('simulation_results')
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.8))
    for label,x in sim[(sim.scenario=='correct')&(sim.mu==4)&(sim.alpha==.5)].groupby('method'):
        ax.plot(x.p,x.rmse,'o-',label=label.title() if label!='EB' else label)
    ax.legend()
    ax.set(title='Known prior, mean 4, alpha 0.5',xlabel='Reporting probability',ylabel='Reconstruction RMSE')
    u=sim[(sim.p<1)&(sim.method=='EB')].groupby('scenario').rmse.mean()
    keys=['correct','low','high','alpha_error','p_error','heterogeneous','batch']
    b.barh(['Correct','Low mean','High mean','Wrong alpha','Wrong p','Two types','Batch shock'],u.loc[keys],color=[C[1]]+[C[0]]*6)
    b.invert_yaxis()
    b.set(title='Prior and reporting stress tests',xlabel='Average EB RMSE over cells with p < 1')
    savefig('04_simulation')
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.8))
    z=read('nowcasting_metrics')
    u=z[(z.H==180)&(z.dimension=='all')&(z.crime=='total')&z.field.str.startswith('lag')]
    for k,g in u.groupby('method'):
        for a,metric in [(ax,'rmse'),(b,'mae')]:
            a.plot(g.field.str[3:],g[metric],marker='o',label=k,alpha=.9)
            a.set(title=metric.upper(),xlabel='Lag in weeks',ylabel='Count error')
    b.legend(ncol=2)
    savefig('05_recovery')
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.8))
    u=read('posterior_calibration').query("method=='N3'")
    ax.plot(u.level,u.empirical,'o-',label='Observed')
    ax.plot(u.level,u.predicted_mass,'x--',label='Mass inside interval')
    ax.plot([50,95],[.5,.95],ls=':',c='gray',label='Nominal')
    ax.set(title='Lag 1 posterior intervals',xlabel='Nominal coverage (%)',ylabel='Probability')
    ax.legend()
    u=z[(z.H==180)&(z.field=='lag1')&(z.dimension=='intensity')&(z.crime=='total')]
    for k in ['N0','N1','N3']:
        b.plot(['<0.25','0.25–0.5','0.5–1','1–2','≥2'],u[u.method==k].bias,marker='o',label=k)
    b.set(title='Bias by prior intensity',xlabel='52-week historical mean',ylabel='Estimate minus mature count')
    b.legend()
    savefig('06_calibration')
    z=read('bootstrap_results')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,met in zip(axes,['deviance','rmse']):
        h=z[(z.stage=='forecast')&(z.block==13)&(z.metric==met)&z.comparison.isin(['F1-F0','F2-F0','F3-F0','F4-F0','Oracle-F0'])]
        for i,r in enumerate(h.itertuples()):
            ax.plot([r.lower,r.upper],[i,i],color=C[i])
            ax.scatter(r.delta,i,color=C[i],s=32)
        ax.axvline(0,ls=':',color='gray')
        ax.set_yticks(range(len(h)),['Direct','EB','Fusion','Fusion + uncertainty','Oracle (offline)'])
        ax.invert_yaxis()
        ax.tick_params(axis='x',rotation=20)
        ax.set(title='Poisson deviance' if met=='deviance' else 'RMSE',xlabel='Difference vs. F0 (13-week blocks, 95% CI)')
    savefig('07_forecast')
    u=read('downstream_metrics').query("unit=='quarter'")
    fig,axes=plt.subplots(2,1,figsize=(9,5.5),sharex=True)
    for ax,met in zip(axes,['deviance','rmse']):
        mat=u.pivot(index='group',columns='model',values=met)
        for k in ['F1','F2','F3','F4']:
            ax.plot(mat.index,mat[k]-mat.F0,marker='.',label=k)
        ax.axhline(0,color='gray',ls=':')
        ax.set_ylabel('Change in '+met)
    axes[0].set_title('Quarterly differences vs. raw XGBoost')
    axes[0].legend(ncol=4,fontsize=8)
    axes[1].tick_params(axis='x',rotation=45)
    savefig('08_quarters')
if __name__=='__main__':plot()

