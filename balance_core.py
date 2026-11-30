import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, detrend

def load_pair(p,s,fs):
    p=pd.read_csv(p,sep='\t'); s=pd.read_csv(s,sep=';')
    x=p[['X(mm)','Y(mm)']].to_numpy(float)
    a=s[['ACC EIXO X','ACC EIXO Y','ACC EIXO Z']].to_numpy(float)
    t=s['DURACAO'].to_numpy(float)/1000; t-=t[0]
    if not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0): raise ValueError('Dados ausentes ou timestamps não crescentes.')
    return np.arange(len(x))/fs,x,t,a

def process(tp,x,ts,a,pulse_p,pulse_s,start,duration,fs,cut,linear):
    t=start+np.arange(round(duration*fs))/fs
    if t[0]+pulse_p<tp[0] or t[-1]+pulse_p>tp[-1] or t[0]+pulse_s<ts[0] or t[-1]+pulse_s>ts[-1]: raise ValueError('Janela fora do intervalo comum; reduza a duração.')
    p=np.column_stack([np.interp(t+pulse_p,tp,z) for z in x.T]); s=np.column_stack([np.interp(t+pulse_s,ts,z) for z in a.T])
    g=s.mean(0); g=g/np.linalg.norm(g); h1=np.array([1.,0.,0.]); h1-=h1.dot(g)*g; h1/=np.linalg.norm(h1); h2=np.cross(h1,g)
    q=s@np.column_stack([h1,h2]); sos=butter(2,cut,fs=fs,output='sos')
    def filt(z): return sosfiltfilt(sos,detrend(z,axis=0,type='linear' if linear else 'constant'),axis=0)
    p=filt(p); q=filt(q); v=np.gradient(p,1/fs,axis=0); acc=np.gradient(v,1/fs,axis=0)
    out=pd.DataFrame(np.column_stack([t,p,v,acc,q]),columns=['tempo','CoP_X_mm','CoP_Y_mm','Vel_X_mm_s','Vel_Y_mm_s','Acc_X_mm_s2','Acc_Y_mm_s2','H1_m_s2','H2_m_s2'])
    metrics={}
    for name,z in [('CoP',p),('Vel',v),('AccCoP',acc),('Smart',q)]:
        r=np.sqrt(np.mean(z*z,axis=0)); metrics.update({name+'_RMS_1':r[0],name+'_RMS_2':r[1],name+'_RMS_total':np.linalg.norm(r)})
    corr=pd.DataFrame(np.corrcoef(np.column_stack([p,v,acc,q]).T)[:6,6:],index=['CoP X','CoP Y','Vel X','Vel Y','Acc X','Acc Y'],columns=['H1','H2'])
    return out,metrics,corr
