"""报告所用的补充数值和资源审计。"""
from tables import read,O,pd,np
def main():
    s=read('seed_metrics')
    print('single values',s.query('model in ["E","G","H","I","J"] and seed>0')[['model','seed','mean_nll','discrete_rps','zero_gap','alpha_mean']].round(7).to_string(index=False))
    a=read('ablation_results').set_index('model')
    print(a[['ratio','intercept','slope','alpha_max','alpha_mean']].round(4).to_string())
    for name in ('alpha_error_audit','alpha_correlations','tail_metrics','period_metrics','zero_bootstrap'):
        df=read(name)
        df=df[df.model.isin(['B','E','D','H','I','E3'])]
        if name=='alpha_error_audit':
            df=df.groupby(['model','subset'])[['mean_alpha','p99','maximum','above2','above5','bias','mse','predicted_variance','variance_ratio']].mean()
        if name=='alpha_correlations':
            df=df[df.feature.isin(['abs_error','abs_pearson','signed_error'])].groupby(['model','feature']).partial_mu.mean().unstack()
        if name in ('tail_metrics','period_metrics'):
            df=df[df.seed.isin([0,-2])][['model','group','n','mean_nll','discrete_rps','bias','cov95']]
        if name=='zero_bootstrap':
            df=df[df.bin.isin([0,4])]
        print(name,df.round(5).to_string())
    man=read('training_manifest')
    print('resources',len(man),man.seconds.sum(),man.gpu_mib.max(),man.peak_rss_mib.max(),len(read('trajectories')))
    print(read('resource_summary').round(4).to_string(index=False))
    print('maxk/tail',s.max_k.max(),s.tail_prob.max())
    b=read('bootstrap_results')
    print(b[(b.comparison=='E-B')&(b.block==13)&(b.metric!='abs_zero_gap')][['model_a','metric','delta','lower','upper']].round(7).to_string(index=False))
    print('mixture results',s[s.seed==-1][['model','mean_nll','discrete_rps']].round(6).to_string(index=False))
if __name__=='__main__':main()

