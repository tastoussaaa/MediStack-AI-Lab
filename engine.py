from pathlib import Path
from time import perf_counter
import sys, platform, sklearn, xgboost
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression as LR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import MinMaxScaler, RobustScaler, OrdinalEncoder
from sklearn.impute import KNNImputer
from sklearn.feature_selection import SelectPercentile, f_classif, mutual_info_classif, RFE, SelectFromModel
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_validate, cross_val_predict, RandomizedSearchCV, RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from itertools import combinations
from functools import partial
import joblib

SEED=42
cv5=StratifiedKFold(5,shuffle=True,random_state=SEED)
class ClipIQR(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        q1,q3=np.percentile(X,[25,75],axis=0); d=q3-q1
        self.lo_=np.where(d>0,q1-1.5*d,-np.inf); self.hi_=np.where(d>0,q3+1.5*d,np.inf); return self
    def transform(self,X): return np.clip(X,self.lo_,self.hi_)
class SignedLog(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self
    def transform(self,X): return np.sign(X)*np.log1p(np.abs(X))
class Interactions(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self
    def transform(self,X):
        X=np.asarray(X); return np.column_stack([X]+[X[:,i]*X[:,j] for i,j in combinations(range(min(4,X.shape[1])),2)])
DEFAULT=dict(impute='median',clip=False,log=False,scale='standard',encode='onehot',engineer=False,select='none',pca=0,balance='none')
def pipeline(model,cfg=None):
    a={**DEFAULT,**(cfg or {})}
    im=KNNImputer(n_neighbors=5) if a['impute']=='knn' else SimpleImputer(strategy=a['impute'])
    scales={'none':'passthrough','standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler()}
    num=Pipeline([('impute',im),('clip',ClipIQR() if a['clip'] else 'passthrough'),('log',SignedLog() if a['log'] else 'passthrough'),('interactions',Interactions() if a['engineer'] else 'passthrough'),('scale',scales[a['scale']])])
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if a['encode']=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
    cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',enc)])
    pre=ColumnTransformer([('num',num,make_column_selector(dtype_include=np.number)),('cat',cat,make_column_selector(dtype_exclude=np.number))],sparse_threshold=0)
    selectors={'none':'passthrough','anova':SelectPercentile(f_classif,percentile=75),'mi':SelectPercentile(partial(mutual_info_classif,random_state=SEED),percentile=75),'rfe':RFE(LR(max_iter=5000),n_features_to_select=.75,step=.25),'embedded':SelectFromModel(RandomForestClassifier(n_estimators=40,random_state=SEED),threshold='median')}
    samplers={'none':'passthrough','ros':RandomOverSampler(random_state=SEED),'smote':SMOTE(random_state=SEED,k_neighbors=3)}
    return ImbPipeline([('prep',pre),('select',selectors[a['select']]),('pca',PCA(n_components=a['pca']) if a['pca'] else 'passthrough'),('balance',samplers[a['balance']]),('model',model)])
def candidates():
    return {'dt':DT(max_depth=5,random_state=SEED),'rf':RandomForestClassifier(50,max_depth=6,random_state=SEED,n_jobs=1),'ada':AdaBoostClassifier(n_estimators=50,random_state=SEED),'knn':KNeighborsClassifier(9),'nb':GaussianNB(),'lr':LR(max_iter=5000),'xgb':XGBClassifier(n_estimators=50,max_depth=3,n_jobs=1,random_state=SEED,eval_metric='logloss')}
def cvscore(est,X,y):
    r=cross_validate(est,X,y,cv=cv5,scoring={'f1':'f1','auc':'roc_auc','recall':'recall','acc':'accuracy'},return_train_score=True,error_score='raise',n_jobs=1)
    return dict(F1=r['test_f1'].mean(),Std=r['test_f1'].std(),Recall=r['test_recall'].mean(),AUC=r['test_auc'].mean(),Accuracy=r['test_acc'].mean(),Gap=(r['train_f1']-r['test_f1']).mean(),Temps=r['fit_time'].sum())

def prep(model, raw_input=True):
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    transformer=ColumnTransformer([('num',num,make_column_selector(dtype_include=np.number)),('cat',cat,make_column_selector(dtype_exclude=np.number))],sparse_threshold=0) if raw_input else num
    return Pipeline([('prep',transformer),('model',model)])

def stack(estimators, final, raw_input=True):
    return StackingClassifier([(name,est if isinstance(est,StackingClassifier) else prep(est,raw_input)) for name,est in estimators],final_estimator=final if isinstance(final,StackingClassifier) else prep(final,False),stack_method='predict_proba',cv=cv5,n_jobs=1)
def build_models():
    models={name:prep(est) for name,est in {'Decision Tree':DT(random_state=SEED),'Bagging':BaggingClassifier(estimator=DT(random_state=SEED),random_state=SEED,n_jobs=1),'Random Forest':RandomForestClassifier(random_state=SEED,n_jobs=1),'AdaBoost':AdaBoostClassifier(random_state=SEED),'XGBoost':XGBClassifier(random_state=SEED,n_jobs=1,eval_metric='logloss')}.items()}
    base=[('dt',DT(max_depth=5,random_state=SEED)),('rf',RandomForestClassifier(50,random_state=SEED,n_jobs=1)),('ada',AdaBoostClassifier(random_state=SEED)),('knn',KNeighborsClassifier(15)),('nb',GaussianNB())]
    rf2=('rf2',RandomForestClassifier(30,max_depth=3,random_state=SEED,n_jobs=1))
    xgb3=('xgb3',XGBClassifier(n_estimators=50,max_depth=2,eval_metric='logloss',n_jobs=1,random_state=SEED))
    models['Classical Stacking']=stack(base,LR(max_iter=5000))
    models['Two-level Stacking']=stack(base,stack([rf2,('lr2',LR(max_iter=5000))],LR(max_iter=5000),False))
    lvl2=stack([xgb3,('lr3',LR(max_iter=5000))],LR(max_iter=5000),False)
    models['Multi-level Stacking']=stack(base,stack([rf2,('nb2',GaussianNB()),('lr2',LR(max_iter=5000))],lvl2,False))
    return models

def fixed_stack(cfg, names=None):
    names=names or ['dt','rf','ada','knn','nb']
    return StackingClassifier([(k,pipeline(candidates()[k],cfg)) for k in names],final_estimator=LR(max_iter=5000),cv=cv5,stack_method='predict_proba',n_jobs=1)
def adaptive(X,y,cfg):
    probs={}; scores={}
    for k,est in candidates().items():
        p=cross_val_predict(pipeline(est,cfg),X,y,cv=cv5,method='predict_proba',n_jobs=1)[:,1]
        probs[k]=p; scores[k]=f1_score(y,p>=.5,zero_division=0)
    chosen=[max(scores,key=scores.get)]
    # Diversité : désaccord moyen des décisions hors pli; poids fixé a priori.
    while len(chosen)<3:
        remain=[k for k in scores if k not in chosen]
        chosen.append(max(remain,key=lambda k:.8*scores[k]+.2*np.mean([np.mean((probs[k]>=.5)!=(probs[j]>=.5)) for j in chosen])))
    return fixed_stack(cfg,chosen),chosen,scores

def load_data():
    cols=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','target']
    pima=pd.read_csv(Path(__file__).resolve().parent/'datasets/diabetes.csv',names=cols)
    pima[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']]=pima[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']].replace(0,np.nan)
    early=pd.read_csv(Path(__file__).resolve().parent/'datasets/early_diabetes.csv').rename(columns={'class':'target'})
    early['target']=early['target'].str.strip().str.lower().map({'positive':1,'negative':0})
    kidney=pd.read_csv(Path(__file__).resolve().parent/'datasets/kidney.csv').rename(columns={'class':'target'})
    kidney['target']=kidney['target'].str.strip().map({'ckd':1,'notckd':0})
    for col in ['sg','al','su']:
        kidney[col]=kidney[col].map(lambda x: str(x) if pd.notna(x) else np.nan)
    raw={'Pima':pima,'Early':early,'Kidney':kidney}
    data={}; audit=[]
    for name,df in raw.items():
        assert df.target.notna().all() and set(df.target)=={0,1}
        features=df.columns.drop('target').tolist()
        clean=df.drop_duplicates().copy()
        conflict=clean.duplicated(subset=features,keep=False)
        audit.append({'Dataset':name,'Initial':len(df),'Variables':len(features),'Manquants':int(df.isna().sum().sum()),'Doublons':len(df)-len(clean),'Profils contradictoires':int(conflict.sum()),'Final':int((~conflict).sum())})
        data[name]=clean.loc[~conflict].reset_index(drop=True)
    return data, pd.DataFrame(audit)

# Fonctions de démonstration, indépendantes des évaluations historiques.
MODEL_LABELS = dict(dt='Decision Tree', rf='Random Forest', ada='AdaBoost', knn='K-Nearest Neighbors', nb='Naive Bayes', lr='Logistic Regression', xgb='XGBoost', ANN='ANN', Stacking='Stacking fixe')

def demo_model(name, X, y, cfg):
    if name == 'Adaptive Stacking':
        return adaptive(X,y,cfg)[:2]
    if name in ('Classical Stacking','Two-level Stacking','Multi-level Stacking'):
        return build_models()[name], []
    if name == 'Stacking':
        return fixed_stack(cfg), []
    model = MLPClassifier(hidden_layer_sizes=(16,),max_iter=2000,random_state=SEED) if name=='ANN' else candidates()[name]
    return pipeline(model,cfg), []

def prepare_input(frame, X, dataset):
    missing = X.columns.difference(frame.columns)
    if len(missing): raise ValueError('Colonnes absentes : '+', '.join(missing))
    if frame.empty: raise ValueError('CSV vide.')
    a=frame.loc[:,X.columns].copy()
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            a[c]=pd.to_numeric(a[c],errors='raise')
            if np.isinf(a[c]).any(): raise ValueError('Valeur infinie : '+c)
        else:
            a[c]=a[c].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
            if dataset=='Kidney' and c in ('sg','al','su'):
                a[c]=a[c].map(lambda v: str(float(v)) if pd.notna(v) else np.nan)
            unknown=set(a[c].dropna())-set(X[c].dropna())
            if unknown: raise ValueError('Catégories inconnues pour '+c+': '+str(unknown))
    if dataset=='Pima':
        cols=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']; a[cols]=a[cols].replace(0,np.nan)
    return a
