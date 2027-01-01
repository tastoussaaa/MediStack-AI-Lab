import ast
import io
import warnings
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from engine import *

st.set_page_config(page_title='MediStack AI Lab',page_icon='🧬',layout='wide')
st.markdown('''<style>
:root {--ink:#29483f;--paper:#fbf6ec;--sage:#dce9df;--peach:#f6d9ca;--shadow:5px 6px 12px #b9aa9238,-4px -4px 10px #ffffffa0;}
.stApp {background:var(--paper);color:var(--ink);}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:linear-gradient(150deg,#dce9df,#c6ddd4);border-radius:0 28px 28px 0;}
[data-testid="stSidebar"] * {color:#29483f!important;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 12px;border-radius:15px;margin:3px 0;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#fff8ed;box-shadow:var(--shadow);}
.block-container {padding-top:2rem;max-width:1450px;}
h1,h2,h3 {color:var(--ink)!important;letter-spacing:-.035em;}
.hero {display:flex;align-items:center;justify-content:space-between;background:linear-gradient(120deg,#f7d9c8,#fbe9d9);color:var(--ink);padding:26px 30px;border-radius:26px;margin-bottom:18px;box-shadow:var(--shadow);border:1px solid #fff8ef;}
.hero h1 {margin:0;font-size:32px;} .hero p {margin:8px 0;color:#47665c;}
.hero svg {width:145px;max-width:28%;height:auto;flex-shrink:0;}
[data-testid="stMetric"] {border:1px solid #fff9ef;border-radius:22px;padding:20px;background:#e1eadb;box-shadow:var(--shadow);}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {background:#f5d6c9;}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {background:#f8e7bb;}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {background:#dce7ee;}
[data-testid="stMetricValue"] {color:#29483f;font-weight:750;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:22px!important;background:#fffaf1;box-shadow:var(--shadow);border-color:#eee5d5!important;}
.stButton button,.stDownloadButton button {border-radius:15px;box-shadow:3px 4px 8px #b9aa9238;font-weight:600;}
.stButton button[kind="primary"] {background:#477b6c;border-color:#477b6c;color:white;}
[data-testid="stDataFrame"] {border-radius:16px;overflow:hidden;}
[data-baseweb="select"]>div,[data-testid="stNumberInput"] input {border-radius:12px;}
</style>''',unsafe_allow_html=True)
ROOT=Path(__file__).resolve().parent
@st.cache_data
def datasets(): return load_data()
@st.cache_data
def read_csv(name): return pd.read_csv(ROOT/'resultats_v4'/name)
data,audit=datasets(); res=read_csv('evaluation.csv'); pred=read_csv('predictions.csv'); prep_results=read_csv('preparation.csv'); choices=read_csv('choix.csv')
st.sidebar.markdown('## 🩺 MediStack AI Lab\nLaboratoire de classification médicale')
name=st.sidebar.selectbox('Dataset',list(data),format_func=lambda x:{'Pima':'Pima Diabetes','Early':'Early Stage Diabetes','Kidney':'Chronic Kidney Disease'}[x])
pages=['Vue générale','Diagnostic','Préparation','Expérimentation','Résultats','Simulation du seuil','Interprétabilité','Prédiction']
icons=['⌂','◉','▤','⚗','▥','◴','◎','✚']
page=st.sidebar.radio('Navigation',pages,format_func=lambda p:icons[pages.index(p)]+'  '+p)
st.sidebar.caption('Projet académique • Ensemble Learning')
df=data[name]; X=df.drop(columns='target'); y=df.target.astype(int)
g=res[res.Dataset==name]; metrics=['F1','Accuracy','Recall','Precision','ROC-AUC','AUPRC']; s=g.groupby('Modele')[metrics+['Temps']].mean().sort_values(['F1','Temps'],ascending=[False,True]); p=prep_results[prep_results.Dataset==name]
art='<svg viewBox="0 0 160 120" xmlns="http://www.w3.org/2000/svg"><rect x="20" y="15" width="110" height="88" rx="20" fill="#fff8eb" stroke="#dfc6b5" stroke-width="2"/><rect x="32" y="28" width="86" height="55" rx="12" fill="#c5ded3"/><path d="M38 57 H53 L62 42 L73 71 L85 49 L92 57 H111" fill="none" stroke="#477b6c" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/><circle cx="130" cy="88" r="23" fill="#e8a88f"/><path d="M130 76 V100 M118 88 H142" stroke="#fff8eb" stroke-width="8" stroke-linecap="round"/></svg>'
desc={'Vue générale':'Explorez les données, les modèles et leurs performances.','Diagnostic':'Comprendre la qualité et la distribution des données.','Préparation':'Comparer les transformations avant apprentissage.','Expérimentation':'Configurer et évaluer vos propres pipelines.','Résultats':'Comparer les performances de notre étude.','Simulation du seuil':'Explorer le compromis précision et rappel.','Interprétabilité':'Comprendre les variables utiles à la prédiction.','Prédiction':'Tester un modèle sur de nouvelles observations.'}
st.markdown(f'<div class="hero"><div><small>MEDISTACK AI LAB · {name}</small><h1>{page}</h1><p>{desc[page]}</p></div>{art}</div>',unsafe_allow_html=True)
st.caption('Prototype académique, non destiné au diagnostic médical.')

def percent_table(frame, cols):
    return frame.style.format({c:'{:.2%}' for c in cols if c in frame.columns},precision=3)
def bars(series,label):
    fig,ax=plt.subplots(figsize=(8,max(2.2,.32*len(series)+.8))); fig.patch.set_facecolor('#fffaf1'); ax.set_facecolor('#fffaf1'); series.sort_values().plot.barh(ax=ax,color=['#87b5a5','#e8ad98','#e4c47c','#a6bdcf']); ax.set_xlabel(label); ax.set_xlim(left=min(0,float(series.min())*1.1)); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
def confusion(cm):
    a,b,c,d=cm.ravel(); cols=st.columns(4)
    for col,label,val in zip(cols,['Vrais négatifs','Faux positifs','Faux négatifs','Vrais positifs'],[a,b,c,d]): col.metric(label,int(val))
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=150)
    fig.patch.set_facecolor('#fffaf1')
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel('Classe prédite', fontsize=10, labelpad=6)
    ax.set_ylabel('Classe réelle', fontsize=10, labelpad=6)
    ax.tick_params(axis='both', labelsize=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=12, color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.tight_layout(pad=0.8)
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)
def cfg_widget(key):
    opts={'impute':['median','mean','knn'],'scale':['standard','none','minmax','robust'],'encode':['onehot','ordinal'],'select':['none','anova','mi','rfe','embedded'],'pca':[0,.90,.95,.99],'balance':['none','ros']+(['smote'] if name=='Pima' else [])}
    labels=['Imputation','Normalisation','Encodage','Sélection des variables','PCA (variance conservée)','Rééquilibrage']; cfg=DEFAULT.copy(); cols=st.columns(3)
    for i,(k,v) in enumerate(opts.items()): cfg[k]=cols[i%3].selectbox(labels[i],v,key=f'{key}_{name}_{k}')
    for col,k,label in zip(cols,['clip','log','engineer'],['Traitement IQR','Log signé','Interactions']): cfg[k]=col.checkbox(label,key=f'{key}_{name}_{k}')
    return cfg

def historical_cfg():
    c=choices[choices.Dataset==name].Configuration.value_counts(); return ast.literal_eval(c.index[0])

def run_captured(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); result=fn()
    return result,sum(issubclass(a.category,ConvergenceWarning) for a in w)

if page=='Vue générale':
    cols=st.columns(4)
    for col,label,value in zip(cols,['Observations','Variables','Configurations évaluées','Meilleur F1 observé'],[len(X),X.shape[1],len(s),f'{s.F1.max():.2%}']): col.metric(label,value)
    left,right=st.columns([3,2])
    with left:
        with st.container(border=True):
            st.subheader('Performance des modèles'); bars(s.F1*100,'F1 moyen (%)')
    with right:
        with st.container(border=True):
            st.subheader('Répartition des classes')
            fig,ax=plt.subplots(figsize=(4,3)); fig.patch.set_facecolor('#fffaf1'); counts=y.value_counts().reindex([0,1],fill_value=0); ax.pie(counts,labels=['Classe 0','Classe 1'],colors=['#9abfb0','#e8ad98'],autopct='%1.0f%%',wedgeprops={'width':.35,'edgecolor':'#fffaf1'}); st.pyplot(fig); plt.close(fig)
            st.write(f'**Candidat observé :** {s.index[0]}'); st.caption('Sélection a posteriori par F1 puis temps en cas d’égalité exacte.')
    with st.container(border=True):
        st.subheader('Parcours expérimental')
        st.write('Données  →  Nettoyage  →  Transformation  →  Sélection / PCA  →  Entraînement  →  Validation  →  Analyse')
    st.caption('Les résultats de l’étude restent inchangés. Les expérimentations interactives sont distinctes.')
elif page=='Diagnostic':
    st.dataframe(audit,use_container_width=True); a,b=st.columns(2)
    with a: st.subheader('Valeurs manquantes après nettoyage'); bars(X.isna().sum(),'Nombre de valeurs')
    with b: st.subheader('Distribution des classes'); bars(y.value_counts().rename(index={0:'Classe 0',1:'Classe 1'}),'Observations')
    st.dataframe(df.describe(include='all'),use_container_width=True)
    u=st.file_uploader('Auditer un autre CSV (sans entraînement)',type='csv')
    if u:
        try:
            d=pd.read_csv(u); st.write(f'{len(d)} lignes, {d.duplicated().sum()} doublons'); st.dataframe(d.isna().sum().rename('Manquants')); st.dataframe(d.describe(include='all'))
        except Exception as e: st.error(str(e))
elif page=='Résultats':
    st.dataframe(percent_table(s,metrics),use_container_width=True); metric=st.selectbox('Métrique',metrics); bars(s[metric]*100,metric+' (%)'); st.info(f'Candidat historique : {s.index[0]}. Un score parfait ne garantit pas la généralisation clinique.')
    m=st.selectbox('Matrice de confusion',s.index); confusion(g[g.Modele==m][['TN','FP','FN','TP']].sum().to_numpy().reshape(2,2))
    st.download_button('Exporter les résultats',s.to_csv().encode('utf-8'),'resultats_'+name+'.csv')
elif page=='Préparation':
    stage=st.selectbox('Technique',p.Etape.unique()); q=p[p.Etape==stage].groupby('Option')[['F1','Gap','Temps']].mean().sort_values('F1',ascending=False); st.dataframe(percent_table(q,['F1','Gap']),use_container_width=True); bars(q.F1*100,'F1 interne (%)'); st.info(f'Option au meilleur F1 interne moyen : {q.index[0]}.')
    st.caption('Sondes RF/LR dans une recherche séquentielle : les options ne sont pas des pipelines complets évalués indépendamment.')
    st.subheader('Configuration historique la plus fréquente'); st.json(historical_cfg()); st.caption('Point de départ exploratoire, pas une configuration optimale garantie.')
elif page=='Expérimentation':
    cfg=cfg_widget('exp'); models=st.multiselect('Modèles',list(candidates())+['ANN','Stacking'],default=['rf','lr'],format_func=lambda m:MODEL_LABELS[m]); signature=(name,str(cfg),tuple(models))
    if st.button('Lancer validation croisée',type='primary'):
        rows=[]
        for m in models:
            try:
                with st.spinner('Évaluation : '+MODEL_LABELS[m]):
                    est,_=demo_model(m,X,y,cfg); r,n=run_captured(lambda:cvscore(est,X,y)); rows.append({'Modèle':MODEL_LABELS[m],**r,'Alertes convergence':n})
            except Exception as e: st.error(f'{m}: {e}')
        st.session_state['experiment']=(signature,pd.DataFrame(rows))
    result=st.session_state.get('experiment')
    if result and result[0]==signature and not result[1].empty:
        q=result[1].set_index('Modèle'); st.dataframe(percent_table(q,['F1','Std','Recall','AUC','Accuracy','Gap']),use_container_width=True); bars(q.F1*100,'F1 validation (%)'); bars(q.Gap*100,'Gap en points'); st.info(f'Meilleur F1 observé : {q.F1.idxmax()}. Plus faible écart-type : {q.Std.idxmin()}. Un gap élevé suggère un risque de surapprentissage, sans le prouver.')
    st.caption('Validation croisée exploratoire à 5 plis. Temps = somme des temps d’entraînement. Les alertes de convergence sont comptées.')
elif page=='Simulation du seuil':
    q=pred[pred.Dataset==name]; m=st.selectbox('Modèle',q.Modele.unique()); q=q[q.Modele==m]; t=st.slider('Seuil',.05,.95,.5,.05); a=q.Vrai; b=q.Proba>=t
    for col,label,value in zip(st.columns(3),['F1','Recall','Precision'],[f1_score(a,b,zero_division=0),recall_score(a,b,zero_division=0),precision_score(a,b,zero_division=0)]): col.metric(label,f'{value:.2%}')
    confusion(confusion_matrix(a,b,labels=[0,1])); rows=[]
    for z in np.linspace(.05,.95,19):
        b=q.Proba>=z; rows.append({'Seuil':z,'F1':f1_score(a,b,zero_division=0),'Recall':recall_score(a,b,zero_division=0),'Precision':precision_score(a,b,zero_division=0)})
    st.line_chart(pd.DataFrame(rows).set_index('Seuil')); st.caption('Simulation descriptive sur prédictions externes historiques, pas une nouvelle validation du seuil.')
elif page=='Interprétabilité':
    q=read_csv('importance.csv'); q=q[q.Dataset==name]; st.subheader('Importance par permutation'); bars(q.groupby('Variable').Importance.mean(),'Variation moyenne du F1'); st.caption('Importance historique de l’Adaptive Stacking : association prédictive, pas causalité ni explication individuelle.')
else:
    m=st.selectbox('Modèle',list(candidates())+['ANN','Stacking','Adaptive Stacking','Classical Stacking','Two-level Stacking','Multi-level Stacking'],format_func=lambda x:MODEL_LABELS.get(x,x)); mode=st.radio('Préparation',['Référence','Configuration historique fréquente','Personnalisée'],horizontal=True) if m not in ['Classical Stacking','Two-level Stacking','Multi-level Stacking'] else 'Référence'; cfg=historical_cfg() if mode=='Configuration historique fréquente' else cfg_widget('demo') if mode=='Personnalisée' else DEFAULT.copy(); sig=(name,m,str(cfg))
    st.caption('Réentraînement de démonstration sur toutes les données. Ni les scores de l’étude ni les seuils historiques ne sont transférables automatiquement.')
    if st.button('Entraîner pour la démonstration',type='primary'):
        try:
            def fit():
                est,selected=demo_model(m,X,y,cfg); est.fit(X,y); return est,selected
            with st.spinner('Entraînement en cours'): (est,selected),alerts=run_captured(fit)
            st.session_state['demo']=(sig,est,selected,alerts); st.session_state.pop('output',None); st.session_state.pop('model_bytes',None)
        except Exception as e: st.error(str(e))
    trained=st.session_state.get('demo')
    if trained and trained[0]==sig:
        _,est,selected,alerts=trained; st.success('Modèle de démonstration entraîné'); st.caption(f'Alertes de convergence : {alerts}');
        if selected: st.write('Modèles sélectionnés : '+', '.join(MODEL_LABELS[k] for k in selected))
        if st.button('Préparer la sauvegarde du modèle'):
            buf=io.BytesIO(); joblib.dump({'model':est,'dataset':name,'configuration':cfg,'columns':list(X.columns),'selected':selected},buf); st.session_state['model_bytes']=(sig,buf.getvalue())
        saved=st.session_state.get('model_bytes')
        if saved and saved[0]==sig: st.download_button('Télécharger le modèle entraîné',saved[1],f'{name}_{m}.joblib'); st.caption('À recharger uniquement depuis une source de confiance, avec les mêmes versions Python et bibliothèques.')
        t=st.slider('Seuil de démonstration',.05,.95,.5,.05); vals={}; cols=st.columns(3)
        for i,c in enumerate(X):
            col=cols[i%3]; vals[c]=col.number_input(c,value=float(X[c].median()),key=f'{name}_{c}') if pd.api.types.is_numeric_dtype(X[c]) else col.selectbox(c,sorted(X[c].dropna().unique()),key=f'{name}_{c}')
        st.download_button('Modèle de CSV',pd.DataFrame([vals]).to_csv(index=False),'exemple.csv'); u=st.file_uploader('CSV de prédiction en masse',type='csv')
        input_sig=(str(vals),u.getvalue() if u else None)
        if st.button('Prédire',type='primary'):
            try:
                a=prepare_input(pd.read_csv(u) if u else pd.DataFrame([vals]),X,name); proba=est.predict_proba(a)[:,1]; out=pd.DataFrame({'Score classe 1':proba,'Classe prédite':(proba>=t).astype(int)}); st.session_state['output']=(sig,t,input_sig,out)
            except Exception as e: st.error(str(e))
        out=st.session_state.get('output')
        if out and out[:3]==(sig,t,input_sig):
            q=out[3]; st.dataframe(percent_table(q,['Score classe 1']),use_container_width=True); st.download_button('Exporter les prédictions',q.to_csv(index=False),'predictions_demo.csv'); st.caption('Scores du modèle, non probabilités cliniques validées.')
