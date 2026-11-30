import streamlit as st
import pandas as pd
import numpy as np
from balance_core import load_pair,process
st.set_page_config(page_title='Equilíbrio | Módulo 1',layout='wide')
st.title('Equilíbrio estático — Módulo 1')
st.caption('Importação, sincronização, segmentação e processamento de um par por vez.')
if 'records' not in st.session_state: st.session_state.records={}
c1,c2=st.columns(2)
p=c1.file_uploader('Plataforma — TXT',type=['txt']); s=c2.file_uploader('Smartphone — CSV',type=['csv'])
subject=c1.text_input('Código do participante','P01'); trial=c2.selectbox('Tentativa',[1,2,3]); condition=st.text_input('Condição','OA')
fs=st.sidebar.number_input('Frequência da plataforma (Hz; provisória)',10.,100.,30.)
cut=st.sidebar.selectbox('Corte passa-baixa (Hz)',[0.5,1.,2.,4.,6.],index=2)
linear=st.sidebar.checkbox('Detrend linear',False)
start=st.sidebar.number_input('Início após o pulso (s)',0.,60.,7.)
duration=st.sidebar.number_input('Duração (s)',1.,60.,28.)
if p and s:
    try:
        tp,x,ts,a=load_pair(p,s,fs)
        st.write(f'Plataforma: {len(tp)} amostras | Smartphone: {len(ts)} amostras | frequência efetiva: {(len(ts)-1)/(ts[-1]-ts[0]):.2f} Hz')
        st.subheader('Inspecione o evento mecânico nos registros brutos')
        st.line_chart(pd.DataFrame(x,index=tp,columns=['CoP X','CoP Y']))
        st.line_chart(pd.DataFrame(a,index=ts,columns=['ACC X','ACC Y','ACC Z']))
        st.caption('Ajuste manualmente o início do mesmo evento, em segundos de cada registro. Os padrões são apenas exemplos do primeiro par.')
        u,v=st.columns(2); pp=u.number_input('Pulso plataforma (s)',0.,float(tp[-1]),min(49/fs,float(tp[-1])),step=0.001,format='%.3f'); ps=v.number_input('Pulso smartphone (s)',0.,float(ts[-1]),min(2.032,float(ts[-1])),step=0.001,format='%.3f')
        out,m,corr=process(tp,x,ts,a,pp,ps,start,duration,fs,cut,linear)
        st.subheader('Sinais sincronizados'); st.line_chart(out.set_index('tempo')[['CoP_X_mm','CoP_Y_mm']]); st.line_chart(out.set_index('tempo')[['H1_m_s2','H2_m_s2']]); st.subheader('Correlação exploratória no atraso zero'); st.dataframe(corr)
        st.dataframe(pd.DataFrame([m])); st.download_button('Exportar séries processadas',out.to_csv(index=False),'series.csv')
        if st.button('Registrar tentativa no banco'): st.session_state.records[(subject,condition,trial)]={'participante':subject,'condicao':condition,'tentativa':trial,'fs':fs,'corte':cut,'detrend':linear,'inicio':start,'duracao':duration,'pulso_plataforma':pp,'pulso_smartphone':ps,'arquivo_plataforma':p.name,'arquivo_smartphone':s.name,**m}; st.success('Tentativa registrada ou atualizada.')
    except Exception as e: st.error(str(e))
if st.session_state.records:
    st.subheader('Banco acumulado nesta sessão'); df=pd.DataFrame(st.session_state.records.values()); st.dataframe(df); st.download_button('Exportar banco de tentativas',df.to_csv(index=False),'indicadores.csv')
st.warning('30 Hz da plataforma é hipótese. H1/H2 usam orientação média, sem correção gravitacional dinâmica. Confirme eixos e pulsos antes de registrar. Banco em memória: exporte antes de fechar.')
