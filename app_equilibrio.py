import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from balance_core import load_pair,process
st.set_page_config(page_title='Equilíbrio | Módulo 1 v2',layout='wide')
st.title('Equilíbrio estático — Módulo 1 v2')
st.caption('Eixos originais: plataforma X/Y; smartphone X/Z. Sem rotação espacial.')
if 'records_v2' not in st.session_state: st.session_state.records_v2={}
c1,c2=st.columns(2)
p=c1.file_uploader('Plataforma — TXT',type=['txt']); s=c2.file_uploader('Smartphone — CSV',type=['csv'])
subject=c1.text_input('Código do participante','P01'); trial=c2.selectbox('Tentativa',[1,2,3]); condition=st.text_input('Condição','OA')
fs=st.sidebar.number_input('Frequência plataforma (Hz; provisória)',10.,100.,30.)
cut=st.sidebar.selectbox('Corte passa-baixa (Hz)',[0.5,1.,2.,4.,6.],index=2)
linear=st.sidebar.checkbox('Detrend linear',False)
start=st.sidebar.number_input('Início após pulso (s)',0.,60.,7.)
duration=st.sidebar.number_input('Duração (s)',1.,60.,28.)
ml= -1 if st.sidebar.checkbox('Inverter sinal ML do smartphone') else 1
ap= -1 if st.sidebar.checkbox('Inverter sinal AP do smartphone') else 1
st.sidebar.caption('Defina os sinais pela convenção física dos aparelhos, não pela maximização de correlação.')
if p is not None and s is not None:
    try:
        tp,x,ts,a=load_pair(p,s,fs)
        st.write(f'Plataforma: {len(tp)} amostras | Smartphone: {len(ts)} amostras | frequência efetiva: {(len(ts)-1)/(ts[-1]-ts[0]):.2f} Hz')
        st.subheader('Sincronização manual')
        st.caption('Os tempos iniciais são exemplos de Abner OA1. Confirme o mesmo evento mecânico em ambos os registros.')
        u,v=st.columns(2)
        key=p.file_id+s.file_id+str(fs)
        pp=u.number_input('Pulso plataforma (s)',0.,float(tp[-1]),min(49/fs,float(tp[-1])),step=0.001,format='%.3f',key='pp'+key)
        ps=v.number_input('Pulso smartphone (s)',0.,float(ts[-1]),min(2.032,float(ts[-1])),step=0.001,format='%.3f',key='ps'+key)
        for title,t,z,names,pulse in [('Plataforma',tp,x,['CoP ML','CoP AP'],pp),('Smartphone',ts,a,['ACC ML (X)','ACC vertical (Y)','ACC AP (Z)'],ps)]:
            fig=go.Figure()
            for i,n in enumerate(names): fig.add_scatter(x=t,y=z[:,i],name=n,mode='lines')
            fig.add_vline(x=pulse,line_dash='dash'); fig.add_vrect(x0=pulse+start,x1=pulse+start+duration,opacity=.12,line_width=0)
            fig.update_layout(title=title,xaxis_title='Tempo original (s)'); st.plotly_chart(fig,use_container_width=True)
        out,m,corr=process(tp,x,ts,a,pp,ps,start,duration,fs,cut,linear,ml,ap)
        st.subheader('Sinais sincronizados — CoP e aceleração original')
        for axis in ['ML','AP']:
            fig=make_subplots(specs=[[{'secondary_y':True}]])
            fig.add_trace(go.Scatter(x=out.tempo,y=out[f'CoP_{axis}_mm'],name='CoP'),secondary_y=False)
            fig.add_trace(go.Scatter(x=out.tempo,y=out[f'Smart_ACC_{axis}_m_s2'],name='Smartphone'),secondary_y=True)
            fig.update_yaxes(title_text='CoP (mm)',secondary_y=False); fig.update_yaxes(title_text='Aceleração específica (m/s²)',secondary_y=True)
            fig.update_layout(title=axis,xaxis_title='Tempo após pulso (s)'); st.plotly_chart(fig,use_container_width=True)
        st.caption('Escalas verticais distintas; sobreposição não demonstra concordância absoluta.')
        st.subheader('Correlação exploratória no atraso zero'); st.dataframe(corr)
        st.subheader('Indicadores por tentativa'); st.dataframe(pd.DataFrame([m]))
        st.download_button('Exportar séries processadas',out.to_csv(index=False),f'{subject}_{condition}_{trial}_series.csv')
        if st.button('Registrar tentativa no banco'):
            if not subject.strip() or not condition.strip(): st.error('Informe participante e condição.')
            else:
                st.session_state.records_v2[(subject,condition,trial)]={'participante':subject,'condicao':condition,'tentativa':trial,'fs':fs,'corte':cut,'detrend':linear,'inicio':start,'duracao':duration,'pulso_plataforma':pp,'pulso_smartphone':ps,'sinal_ML':ml,'sinal_AP':ap,'arquivo_plataforma':p.name,'arquivo_smartphone':s.name,**m,**{f'r_{r}_{c}':corr.loc[r,c] for r in corr.index for c in corr.columns}}
                st.success('Tentativa registrada ou atualizada.')
    except Exception as e: st.error(str(e))
if st.session_state.records_v2:
    st.subheader('Banco acumulado nesta sessão'); df=pd.DataFrame(st.session_state.records_v2.values()).sort_values(['participante','condicao','tentativa']); st.dataframe(df); st.download_button('Exportar banco de tentativas',df.to_csv(index=False),'indicadores_v2.csv')
st.warning('30 Hz da plataforma é hipótese. A aceleração contém contribuição gravitacional dinâmica. Integrações são exploratórias e não representam deslocamento real validado. Banco em memória: exporte antes de fechar.')
