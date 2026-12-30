"""DA380 Team 3 M2 reproducible input analysis. Fixed seed: 380.
Run from project root: python src/run_analysis.py
All operational values not observed in the data are explicitly labeled assumption.
"""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, special, optimize
from statsmodels.graphics.tsaplots import plot_acf

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'Hospital_Wait_Time_Original.csv'
OUT=ROOT/'results'/'m2_inputs'; PLOTS=OUT/'plots'; OUT.mkdir(parents=True, exist_ok=True); PLOTS.mkdir(exist_ok=True)
SEED=380; RNG=np.random.default_rng(SEED); BOOTSTRAP_REPLICATES=999

raw=pd.read_csv(DATA)
time_cols=['ActualArrivalTime','CheckInTime','TriageCompleteTime','ProviderStartTime','ProviderEndTime','TestsCompleteTime','DischargeTime']
df=raw.copy()
for c in time_cols: df[c+'_dt']=pd.to_datetime(df[c],format='%d-%m-%Y %H:%M',errors='coerce')

def num(c): return pd.to_numeric(df[c],errors='coerce')
def delta(a,b): return (df[b+'_dt']-df[a+'_dt']).dt.total_seconds()/60

# Derived durations and waits. Field definitions follow the source; negative values are retained in audit, not silently repaired.
df['InterarrivalWithinDay_Min']=np.nan
arr=df[['ActualArrivalTime_dt']].copy(); arr['date']=arr['ActualArrivalTime_dt'].dt.date
arr=arr.dropna().sort_values('ActualArrivalTime_dt'); arr['interarrival']=arr.groupby('date')['ActualArrivalTime_dt'].diff().dt.total_seconds()/60
df.loc[arr.index,'InterarrivalWithinDay_Min']=arr['interarrival']
df['Registration_wait_observed_min']=num('RegistrationWaitTimeTime')
df['Nurse_wait_proxy_min']=num('CheckInToNurseTime')
df['Triage_to_provider_wait_min']=num('TriageToProviderStartTime')
df['Triage_service_recorded_min']=num('NurseToTriageCompleteTime')
df['Consultation_service_min']=delta('ProviderStartTime','ProviderEndTime')
df['Post_provider_tests_delay_proxy_min']=delta('ProviderEndTime','TestsCompleteTime')
df['Post_tests_discharge_delay_proxy_min']=delta('TestsCompleteTime','DischargeTime')
df['time_in_system_observed_min']=num('TotalTimeInHospital')

# Audit
missing=pd.DataFrame({'column':raw.columns,'missing_count':raw.isna().sum().values,'missing_pct':(raw.isna().mean().values*100).round(3)})
missing.to_csv(OUT/'missing_values.csv',index=False)
quality={'source_rows':int(len(df)),'source_columns':int(raw.shape[1]),'unique_patient_ids':int(df.PatientID.nunique()),'duplicate_patient_ids':int(df.PatientID.duplicated().sum()),'parsed_timestamp_counts':{c:int(df[c+'_dt'].notna().sum()) for c in time_cols},'dates_observed':int(df['ActualArrivalTime_dt'].dt.date.nunique()),'abandonment_records_available':False,'note':'No explicit left-queue indicator or patience-time observation is present. Dataset is used as previously accepted by the team; written instructor approval evidence remains TODO.'}
(OUT/'data_audit_summary.json').write_text(json.dumps(quality,indent=2))

# Real-data KPI table. Registration wait is available only for a subset; total observed wait is complete-case sum of observed wait fields.
wait_cols=['Registration_wait_observed_min','Nurse_wait_proxy_min','Triage_to_provider_wait_min']
for c in wait_cols: df[c]=pd.to_numeric(df[c],errors='coerce')
wait_components=df[wait_cols].where(df[wait_cols]>=0)  # negative elapsed intervals are invalid as waits and are excluded, not repaired
wait_sum=wait_components.sum(axis=1,min_count=1)
real_rows=[]
for c,label in zip(wait_cols,['Registration wait (observed field)','Check-in to nurse (proxy)','Triage complete to provider start']):
 x=df[c].dropna(); x=x[x>=0]; real_rows.append({'metric':label,'n':len(x),'mean_min':x.mean(),'median_min':x.median(),'pct_wait_under_5':(x<5).mean()*100,'pct_wait_over_5':(x>5).mean()*100,'source':'real dataset'})
x=wait_sum.dropna(); real_rows.append({'metric':'Total observed waits (sum of available stage fields)','n':len(x),'mean_min':x.mean(),'median_min':x.median(),'pct_wait_under_5':(x<5).mean()*100,'pct_wait_over_5':(x>5).mean()*100,'source':'real dataset; missing registration values and negative intervals excluded per component; partial sum only'})
x=df.time_in_system_observed_min.dropna(); real_rows.append({'metric':'Time in system','n':len(x),'mean_min':x.mean(),'median_min':x.median(),'pct_wait_under_5':np.nan,'pct_wait_over_5':np.nan,'source':'TotalTimeInHospital'})
real_kpi=pd.DataFrame(real_rows); real_kpi.to_csv(OUT/'real_data_kpis.csv',index=False)

# Capacity vs observed wait: raw data shows weak association; no causal capacity mechanism is inferred.
df['arrival_hour']=df['ActualArrivalTime_dt'].dt.hour; df['arrival_date']=df['ActualArrivalTime_dt'].dt.date; df['arrival_day_of_week']=df['ActualArrivalTime_dt'].dt.day_name()
groups=[]
for by in ['arrival_hour','arrival_date','arrival_day_of_week','ProvidersOnShift','NursesOnShift']:
 g=df.groupby(by,dropna=False).agg(n=('PatientID','size'),providers_mean=('ProvidersOnShift','mean'),nurses_mean=('NursesOnShift','mean'),triage_provider_wait_mean=('Triage_to_provider_wait_min','mean'),triage_provider_wait_median=('Triage_to_provider_wait_min','median'),pct_wait_under_5=('Triage_to_provider_wait_min',lambda z:(z<5).mean()*100),time_in_system_mean=('time_in_system_observed_min','mean')).reset_index()
 g.insert(0,'grouping',by); groups.append(g.rename(columns={by:'group_value'}))
pd.concat(groups,ignore_index=True).to_csv(OUT/'capacity_wait_grouped.csv',index=False)
corr=[]
for c in ['ProvidersOnShift','NursesOnShift','FacilityOccupancyRate','StaffToPatientRatio']:
 for target in ['Triage_to_provider_wait_min','time_in_system_observed_min']:
  z=df[[c,target]].apply(pd.to_numeric,errors='coerce').dropna(); corr.append({'capacity_or_load_variable':c,'outcome':target,'n':len(z),'pearson_r':z[c].corr(z[target]),'spearman_r':z[c].corr(z[target],method='spearman')})
pd.DataFrame(corr).to_csv(OUT/'capacity_wait_correlations.csv',index=False)
for x,y,title,filename in [('ProvidersOnShift','Triage_to_provider_wait_min','Providers on shift vs triage-to-provider wait','providers_vs_wait.png'),('NursesOnShift','Triage_to_provider_wait_min','Nurses on shift vs triage-to-provider wait','nurses_vs_wait.png'),('arrival_hour','Triage_to_provider_wait_min','Hour vs triage-to-provider wait','hour_vs_wait.png')]:
 plt.figure(figsize=(7,4)); plt.scatter(df[x],df[y],s=8,alpha=.25); plt.xlabel(x); plt.ylabel('Wait (minutes)'); plt.title(title); plt.tight_layout(); plt.savefig(PLOTS/filename,dpi=150); plt.close()
for grouping,filename in [('arrival_hour','provider_wait_by_hour.png'),('arrival_day_of_week','provider_wait_by_weekday.png')]:
 g=df.groupby(grouping).agg(wait=('Triage_to_provider_wait_min','mean'),providers=('ProvidersOnShift','mean'),nurses=('NursesOnShift','mean')).reset_index()
 plt.figure(figsize=(8,4)); plt.plot(g[grouping].astype(str),g['wait'],marker='o',label='Mean provider wait'); plt.ylabel('Mean wait (minutes)'); plt.xlabel(grouping); plt.title(f'Provider wait by {grouping}'); plt.xticks(rotation=35); plt.tight_layout(); plt.savefig(PLOTS/filename,dpi=150); plt.close()

# Distribution fits: >=3 candidates. Triage is bounded to observed [min,max], so compare scaled Beta, Uniform and truncated Normal.
candidates={'Exponential':stats.expon,'Gamma':stats.gamma,'Lognormal':stats.lognorm,'Weibull':stats.weibull_min}
inputs={'Interarrival_within_day':df.InterarrivalWithinDay_Min,'Triage_service_bounded':df.Triage_service_recorded_min,'Consultation_service':df.Consultation_service_min,'Post_provider_tests_delay_proxy':df.Post_provider_tests_delay_proxy_min,'Post_tests_discharge_delay_proxy':df.Post_tests_discharge_delay_proxy_min}
fit_rows=[]; best_params={}

def fit_bounded_triage(x):
 lo,hi=float(np.min(x)),float(np.max(x)); span=hi-lo; z=(x-lo)/span
 out=[]
 for name,dist in [('Scaled_Beta',stats.beta),('Scaled_Uniform',stats.uniform),('Scaled_Truncated_Normal',stats.truncnorm)]:
  if name=='Scaled_Beta':
   zfit=np.clip(z,1e-6,1-1e-6); a,b,loc,scale=dist.fit(zfit,floc=0,fscale=1); params=[a,b,lo,span]; logpdf=dist.logpdf(z,a,b,loc=0,scale=1)-np.log(span); k=2
  elif name=='Scaled_Uniform':
   params=[lo,span]; logpdf=dist.logpdf(z,loc=0,scale=1)-np.log(span); k=0
  else:
   a,b,loc,scale=dist.fit(x,floc=lo,fscale=span); params=[a,b,lo,span]; logpdf=dist.logpdf(x,a,b,loc=lo,scale=span); k=2
  ll=float(np.sum(logpdf)); aic=2*k-2*ll
  if name=='Scaled_Beta': cdf=lambda v: dist.cdf((v-lo)/span,*params[:2],loc=0,scale=1)
  elif name=='Scaled_Uniform': cdf=lambda v: dist.cdf((v-lo)/span,loc=0,scale=1)
  else: cdf=lambda v: dist.cdf(v,*params)
  ks=stats.kstest(x,cdf)
  out.append((aic,name,params,ks.statistic))
 return out

for name,series in inputs.items():
 x=pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().to_numpy(); x=x[np.isfinite(x)&(x>0)]
 if len(x)<30: continue
 local=[]
 if name=='Triage_service_bounded':
  triage_min,triage_max=float(x.min()),float(x.max())
  for aic,dname,params,ksstat in fit_bounded_triage(x):
   fit_rows.append({'input':name,'distribution':dname,'n':len(x),'AIC':aic,'KS_statistic':ksstat,'KS_pvalue_naive':'not calibrated after fitting','parameters':json.dumps(params),'support_min':triage_min,'support_max':triage_max})
   local.append((aic,dname,params))
  _,dn,pa=min(local,key=lambda t:t[0]); best_params[name]={'distribution':dn,'params':pa,'n':len(x),'support':[triage_min,triage_max]}
 else:
  for dname,dist in candidates.items():
   try:
    params=dist.fit(x,floc=0); ll=float(np.sum(dist.logpdf(x,*params))); k=len(params)-1; aic=2*k-2*ll; ks=stats.kstest(x,dist.cdf,args=params)
    fit_rows.append({'input':name,'distribution':dname,'n':len(x),'AIC':aic,'KS_statistic':ks.statistic,'KS_pvalue_naive':ks.pvalue,'parameters':json.dumps([float(v) for v in params])})
    local.append((aic,dname,[float(v) for v in params]))
   except Exception as e: fit_rows.append({'input':name,'distribution':dname,'n':len(x),'AIC':np.nan,'KS_statistic':np.nan,'KS_pvalue_naive':np.nan,'parameters':str(e)})
  _,dn,pa=min(local,key=lambda t:t[0]); best_params[name]={'distribution':dn,'params':pa,'n':len(x)}
 # Plots for selected fit
 if name=='Triage_service_bounded':
  dn=best_params[name]['distribution']; pa=best_params[name]['params']; lo,span=pa[-2:]; xx=np.linspace(lo,lo+span,250)
  if dn=='Scaled_Beta': pdf=stats.beta.pdf((xx-lo)/span,*pa[:2])/span
  elif dn=='Scaled_Uniform': pdf=stats.uniform.pdf((xx-lo)/span)/span
  else: pdf=stats.truncnorm.pdf(xx,*pa)
 else:
  dn=best_params[name]['distribution']; pa=best_params[name]['params']; dist=candidates[dn]; xx=np.linspace(max(1e-5,x.min()),np.quantile(x,.995),250); pdf=dist.pdf(xx,*pa)
 plt.figure(figsize=(8,4.5)); plt.hist(x,bins=35,density=True,alpha=.65,label='Observed'); plt.plot(xx,pdf,lw=2,label=f'{dn}'); plt.xlabel('Minutes'); plt.ylabel('Density'); plt.title(f'{name}: histogram and selected fit'); plt.legend(); plt.tight_layout(); plt.savefig(PLOTS/f'{name}_hist_fit.png',dpi=150); plt.close()
 probs=(np.arange(1,len(x)+1)-.5)/len(x); obs=np.sort(x)
 if name=='Triage_service_bounded':
  if dn=='Scaled_Beta': theor=lo+span*stats.beta.ppf(probs,*pa[:2])
  elif dn=='Scaled_Uniform': theor=lo+span*stats.uniform.ppf(probs)
  else: theor=stats.truncnorm.ppf(probs,*pa)
 else: theor=dist.ppf(probs,*pa)
 plt.figure(figsize=(5.5,5.5)); plt.scatter(theor,obs,s=7,alpha=.4); lim=max(np.nanmax(theor),np.nanmax(obs)); plt.plot([0,lim],[0,lim],'--'); plt.xlabel('Theoretical quantiles'); plt.ylabel('Observed quantiles'); plt.title(f'{name}: Q-Q ({dn})'); plt.tight_layout(); plt.savefig(PLOTS/f'{name}_qq.png',dpi=150); plt.close()

pd.DataFrame(fit_rows).to_csv(OUT/'distribution_fitting_results.csv',index=False)
(OUT/'best_fit_parameters.json').write_text(json.dumps(best_params,indent=2))

# Parametric-bootstrap KS, 999 replicates, for selected positive continuous fits except bounded triage (bounded fit reported with empirical support caveat).
boot=[]
bootstrap_cache=OUT/'parametric_bootstrap_ks.csv'
_cached=pd.read_csv(bootstrap_cache) if bootstrap_cache.exists() else pd.DataFrame()
_cache_ok=(len(_cached)>0 and set(_cached.input.astype(str))==set(best_params) and all((_cached.loc[_cached.input!='Triage_service_bounded','bootstrap_replicates']==BOOTSTRAP_REPLICATES)))
def fast_mle_refit(x, distribution):
 # Exact/standard MLE updates for the four fixed-location families used above.
 x=np.asarray(x,dtype=float); x=x[np.isfinite(x)&(x>0)]; lx=np.log(x); mean=float(np.mean(x)); meanlog=float(np.mean(lx))
 if distribution=='Exponential': return (0.0,mean)
 if distribution=='Lognormal': return (float(np.std(lx,ddof=0)),0.0,float(np.exp(meanlog)))
 if distribution=='Gamma':
  target=np.log(mean)-meanlog
  shape=optimize.brentq(lambda k: np.log(k)-special.digamma(k)-target,1e-3,1e6)
  return (float(shape),0.0,float(mean/shape))
 if distribution=='Weibull':
  def equation(k):
   w=np.exp(k*lx-np.max(k*lx)); return float(np.sum(w*lx)/np.sum(w)-meanlog-1/k)
  shape=optimize.brentq(equation,0.05,100.0)
  scale=float(np.mean(x**shape)**(1/shape))
  return (float(shape),0.0,scale)
 raise ValueError(distribution)
if _cache_ok:
    boot=_cached.to_dict(orient='records')
else:
    for nm,spec in best_params.items():
        if nm=='Triage_service_bounded':
            boot.append({'input':nm,'distribution':spec['distribution'],'n':spec['n'],'bootstrap_replicates':0,'bootstrap_KS_pvalue':np.nan,'status':'bounded fit; constrained-family parametric bootstrap not implemented; AIC and bounded-support KS statistic reported'})
            continue
        x=pd.to_numeric(inputs[nm],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().to_numpy(); x=x[x>0]
        dist=candidates[spec['distribution']]; params=tuple(spec['params']); obs=float(stats.kstest(x,dist.cdf,args=params).statistic); exceed=0
        for b in range(BOOTSTRAP_REPLICATES):
            xb=dist.rvs(*params,size=len(x),random_state=RNG); pb=fast_mle_refit(xb,spec['distribution']); db=float(stats.kstest(xb,dist.cdf,args=pb).statistic); exceed += db>=obs
        boot.append({'input':nm,'distribution':spec['distribution'],'n':len(x),'observed_KS':obs,'bootstrap_replicates':BOOTSTRAP_REPLICATES,'bootstrap_KS_pvalue':(exceed+1)/(BOOTSTRAP_REPLICATES+1),'status':'parametric bootstrap with fast MLE refit per replicate'})
pd.DataFrame(boot).to_csv(OUT/'parametric_bootstrap_ks.csv',index=False)

# Arrival profile: per-day 15-minute bins, rate curve, stationarity test, overdispersion and Poisson variance/mean checks.
a=df[['ActualArrivalTime_dt']].dropna().copy(); a['date']=a.ActualArrivalTime_dt.dt.date; a['minute_of_day']=a.ActualArrivalTime_dt.dt.hour*60+a.ActualArrivalTime_dt.dt.minute
a=a[(a.minute_of_day>=7*60)&(a.minute_of_day<18*60)]; a['bin_start_min']=(a.minute_of_day//15)*15
allbins=list(range(7*60,18*60,15)); counts=a.groupby(['date','bin_start_min']).size().unstack(fill_value=0).reindex(columns=allbins,fill_value=0)
rate=counts.mean(axis=0).rename('mean_arrivals_per_15min').reset_index().rename(columns={'index':'bin_start_min'}); rate['rate_per_min']=rate.mean_arrivals_per_15min/15; rate['clock_time']=rate.bin_start_min.map(lambda m:f'{m//60:02d}:{m%60:02d}'); rate.to_csv(OUT/'arrival_rate_15min.csv',index=False)
plt.figure(figsize=(11,4.5)); plt.plot(rate.clock_time,rate.mean_arrivals_per_15min,marker='o'); plt.xticks(rotation=60); plt.ylabel('Mean arrivals / 15 min'); plt.title('Arrival profile (07:00–18:00)'); plt.tight_layout(); plt.savefig(PLOTS/'arrival_rate_15min.png',dpi=150); plt.close()
# Chi-square on hourly counts vs constant expected rate; aggregate counts include zero-count hours.
hour_counts=a.groupby(['date',a.ActualArrivalTime_dt.dt.hour]).size().unstack(fill_value=0).reindex(columns=list(range(7,18)),fill_value=0); hourly=hour_counts.sum(axis=0).to_numpy(); exp=np.repeat(hourly.sum()/len(hourly),len(hourly)); chi=stats.chisquare(hourly,f_exp=exp)
daily=a.groupby('date').size().reindex(counts.index,fill_value=0); daily_vm=float(daily.var(ddof=1)/daily.mean()) if daily.mean()>0 else np.nan
bin_vm=[]
for col in counts.columns:
 x=counts[col].to_numpy(); bin_vm.append({'bin_start':f'{col//60:02d}:{col%60:02d}','mean_count':x.mean(),'variance_count':x.var(ddof=1),'variance_mean_ratio':x.var(ddof=1)/x.mean() if x.mean()>0 else np.nan,'n_days':len(x)})
pd.DataFrame(bin_vm).to_csv(OUT/'arrival_bin_poisson_check.csv',index=False)
arrival_tests={'hourly_chi_square_statistic':float(chi.statistic),'hourly_chi_square_pvalue':float(chi.pvalue),'hourly_counts':{str(h):int(v) for h,v in zip(range(7,18),hourly)},'daily_count_mean':float(daily.mean()),'daily_count_variance':float(daily.var(ddof=1)),'daily_overdispersion_variance_mean_ratio':daily_vm,'daily_overdispersed_vs_poisson_descriptive':bool(daily_vm>1),'interpretation':'Rejects constant hourly arrival intensity if p<0.05; overdispersion ratio >1 indicates daily count variance exceeds Poisson mean. 15-minute variance/mean ratios are reported per bin; these are diagnostics, not proof of a Poisson process.'}
_binratios=pd.DataFrame(bin_vm)['variance_mean_ratio'].dropna()
arrival_tests['15min_bin_variance_mean_ratio_mean']=float(_binratios.mean()) if len(_binratios) else np.nan
arrival_tests['15min_bin_variance_mean_ratio_median']=float(_binratios.median()) if len(_binratios) else np.nan
arrival_tests['15min_bins_ratio_below_1']=int((_binratios<1).sum())
arrival_tests['15min_bins_ratio_above_1']=int((_binratios>1).sum())
(OUT/'arrival_process_tests.json').write_text(json.dumps(arrival_tests,indent=2))

# Independence diagnostics for arrivals and service durations.
ind=[]
series_map={'interarrival_within_day':df.InterarrivalWithinDay_Min,'triage_service_recorded':df.Triage_service_recorded_min,'consultation_service':df.Consultation_service_min}
for label,ser in series_map.items():
 x=pd.to_numeric(ser,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().to_numpy(); x=x[x>0]
 if len(x)>3:
  acf=[float(pd.Series(x).autocorr(lag=k)) for k in range(1,min(11,len(x)-1))]; pd.DataFrame({'lag':range(1,len(acf)+1),'autocorrelation':acf}).to_csv(OUT/f'{label}_autocorrelation.csv',index=False)
  plt.figure(figsize=(8,4)); plot_acf(x,lags=min(30,len(x)-2),zero=False); plt.title(f'ACF: {label}'); plt.tight_layout(); plt.savefig(PLOTS/f'{label}_acf.png',dpi=150); plt.close()
  plt.figure(figsize=(5,5)); plt.scatter(x[:-1],x[1:],s=7,alpha=.3); plt.xlabel('Value at t'); plt.ylabel('Value at t+1'); plt.title(f'Lag-1: {label}'); plt.tight_layout(); plt.savefig(PLOTS/f'{label}_lag1.png',dpi=150); plt.close()
  ind.append({'series':label,'n':len(x),'lag1_autocorrelation':acf[0]})
pd.DataFrame(ind).to_csv(OUT/'additional_independence_summary.csv',index=False)

# Stage summaries and explicit patience/abandonment limitation.
stage_summary=[]
for c in ['Triage_service_recorded_min','Consultation_service_min','Post_provider_tests_delay_proxy_min','Post_tests_discharge_delay_proxy_min']:
 x=pd.to_numeric(df[c],errors='coerce').dropna(); stage_summary.append({'variable':c,'n':len(x),'mean_min':x.mean(),'median_min':x.median(),'min':x.min(),'max':x.max(),'zero_n':int((x==0).sum()),'negative_n':int((x<0).sum())})
pd.DataFrame(stage_summary).to_csv(OUT/'stage_duration_summary.csv',index=False)
(OUT/'patience_time_status.json').write_text(json.dumps({'status':'NOT_OBSERVABLE_IN_DATASET','reason':'No explicit abandoned/left-queue records or patience-time field.','instructor_decision':'TODO: instructor decision on optional assumed patience sensitivity scenario.','baseline_policy':'No abandonment behavior included in baseline.'},indent=2))
summary={'audit':quality,'best_fits':best_params,'arrival_process_tests':arrival_tests,'real_data_kpis_file':'real_data_kpis.csv','capacity_analysis_files':['capacity_wait_grouped.csv','capacity_wait_correlations.csv'],'bootstrap_replicates':BOOTSTRAP_REPLICATES,'patience':'not observable in dataset'}
(OUT/'analysis_summary.json').write_text(json.dumps(summary,indent=2,default=str))
print(json.dumps({'rows':len(df),'real_kpis':real_kpi.to_dict(orient='records'),'arrival_tests':arrival_tests,'capacity_correlations':pd.DataFrame(corr).to_dict(orient='records')},indent=2,default=str))
