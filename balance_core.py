import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, detrend
from scipy.integrate import cumulative_trapezoid

def load_pair(p,s,fs):
    p=pd.read_csv(p,sep='\t'); s=pd.read_csv(s,sep=';')
    x=p[['X(mm)','Y(mm)']].to_numpy(float)
    a=s[['ACC EIXO X','ACC EIXO Y','ACC EIXO Z']].to_numpy(float)
    t=s['DURACAO'].to_numpy(float)/1000; t-=t[0]
    if len(x)<2 or len(t)<2 or not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Dados insuficientes, ausentes ou timestamps não crescentes.')
    return np.arange(len(x))/fs,x,t,a

def process(tp,x,ts,a,pulse_p,pulse_s,start,duration,fs,cut,linear,sign_ml=1,sign_ap=1):
    t=start+np.arange(round(duration*fs))/fs
    if not 0<cut<fs/2: raise ValueError('Corte deve ser inferior à frequência de Nyquist.')
    if t[0]+pulse_p<tp[0] or t[-1]+pulse_p>tp[-1] or t[0]+pulse_s<ts[0] or t[-1]+pulse_s>ts[-1]:
        raise ValueError('Janela fora do intervalo comum; reduza a duração.')
    p=np.column_stack([np.interp(t+pulse_p,tp,z) for z in x.T])
    q=np.column_stack([np.interp(t+pulse_s,ts,z) for z in a[:,[0,2]].T])*[sign_ml,sign_ap]
    sos=butter(2,cut,fs=fs,output='sos')
    def filt(z):
        return sosfiltfilt(sos,detrend(z,axis=0,type='linear' if linear else 'constant'),axis=0)
    p=filt(p); q=filt(q)
    v=np.gradient(p,1/fs,axis=0); acc=np.gradient(v,1/fs,axis=0)
    # Integrações exploratórias: remoção de tendência linear após cada integração.
    sv=detrend(cumulative_trapezoid(q,dx=1/fs,axis=0,initial=0),axis=0,type='linear')
    sd=detrend(cumulative_trapezoid(sv,dx=1/fs,axis=0,initial=0),axis=0,type='linear')
    out=pd.DataFrame({'tempo':t})
    metrics={}
    groups=[('CoP',p,'mm'),('Vel_CoP',v,'mm_s'),('Acc_CoP',acc,'mm_s2'),('Smart_ACC',q,'m_s2'),('Smart_Vel_expl',sv,'m_s'),('Smart_Desl_expl',sd,'m')]
    for name,z,unit in groups:
        for i,axis in enumerate(['ML','AP']): out[f'{name}_{axis}_{unit}']=z[:,i]
        out[f'{name}_resultante_{unit}']=np.linalg.norm(z,axis=1)
        r=np.sqrt(np.mean(z*z,axis=0))
        metrics.update({f'{name}_RMS_ML_{unit}':r[0],f'{name}_RMS_AP_{unit}':r[1],f'{name}_RMS_total_{unit}':np.linalg.norm(r)})
    corr=pd.DataFrame(np.corrcoef(np.column_stack([p,v,acc,q]).T)[:6,6:],index=['CoP ML','CoP AP','Vel CoP ML','Vel CoP AP','Acc CoP ML','Acc CoP AP'],columns=['Smart ML','Smart AP'])
    return out,metrics,corr
