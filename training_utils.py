"""Shared data validation, fixed folds, features, train-only SMOTE and estimators."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
from config import ROOT, CLASS_NAMES, RANDOM_STATE, DATA_DIR, RESULTS_DIR, MODEL_PATH
from features import FEATURE_VERSION, extract_all_features

def dump_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def json_params(params):
    return json.dumps(params,sort_keys=True,ensure_ascii=False)

def load_manifest(dataset):
    df=pd.read_csv(dataset/'manifest.csv',keep_default_na=False)
    required={'image_id','relative_path','label_name','label','sha256','pixel_sha256'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing manifest columns: {required-set(df.columns)}')
    if df.empty or df['image_id'].duplicated().any() or df['pixel_sha256'].duplicated().any() or df['sha256'].duplicated().any():
        raise ValueError('Manifest is empty or contains duplicate image identifiers. Check data/manifest.csv and the prepared train/test folders.')
    for r in df.itertuples():
        path=(dataset/r.relative_path).resolve()
        if not path.is_relative_to(dataset.resolve()) or not path.is_file():
            raise ValueError(f'Invalid image path: {r.relative_path}')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r.sha256:
            raise ValueError(f'Image checksum mismatch: {r.relative_path}')
        if CLASS_NAMES[int(r.label)]!=r.label_name:
            raise ValueError(f'Label mismatch: {r.relative_path}')
    return df.reset_index(drop=True)

def load_features(meta,dataset,results,force=False):
    cache=results/'features.csv'
    signature=hashlib.sha256(meta[['image_id','relative_path','label','sha256']].to_csv(index=False).encode()).hexdigest()
    info={'feature_version':FEATURE_VERSION,'manifest_signature':signature}
    if not force and cache.is_file() and (results/'features_meta.json').is_file():
        if json.loads((results/'features_meta.json').read_text(encoding='utf-8'))==info:
            feat=pd.read_csv(cache)
            if feat['image_id'].tolist()==meta['image_id'].tolist():
                cols=[c for c in feat if c!='image_id']
                arr=feat[cols].to_numpy(dtype=float)
                if len(cols)==55 and np.isfinite(arr).all():
                    print(f'Using verified feature cache: {len(feat)} x {len(cols)}',flush=True)
                    return arr,cols
    records=[]
    for i,r in enumerate(meta.itertuples(),1):
        features=extract_all_features(dataset/r.relative_path)
        records.append({'image_id':r.image_id,**features})
        if i%100==0 or i==len(meta):
            print(f'Features: {i}/{len(meta)}',flush=True)
    feat=pd.DataFrame(records)
    cols=[c for c in feat if c!='image_id']
    arr=feat[cols].to_numpy(dtype=float)
    if len(cols)!=55 or not np.isfinite(arr).all():
        raise ValueError('Invalid feature matrix')
    feat.to_csv(cache,index=False)
    dump_json(results/'features_meta.json',info)
    return arr,cols

def make_split(meta,patient_map=None):
    y=meta['label'].to_numpy(dtype=int)
    groups=None
    if patient_map:
        mapping=pd.read_csv(patient_map,dtype=str,keep_default_na=False)
        if not {'relative_path','patient_id'}.issubset(mapping.columns) or mapping['relative_path'].duplicated().any():
            raise ValueError('Patient map must have unique relative_path and patient_id columns.')
        joined=meta[['relative_path']].merge(mapping[['relative_path','patient_id']],on='relative_path',how='left',validate='one_to_one')
        if joined['patient_id'].isna().any() or (joined['patient_id'].str.strip()=='').any():
            raise ValueError('Patient map must identify every image; never infer patient IDs from image numbers.')
        groups=joined['patient_id'].to_numpy()
        for c in range(3):
            if len(set(groups[y==c]))<6:
                raise ValueError('Patient-group evaluation needs at least 6 distinct patient IDs per class for this 5-fold design.')
        outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
        tr,te=next(outer.split(meta,y,groups))
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
        folds=list(cv.split(meta.iloc[tr],y[tr],groups[tr]))
        mode='verified_patient_group_split'
    else:
        tr,te=train_test_split(np.arange(len(meta)),test_size=.2,stratify=y,random_state=RANDOM_STATE)
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
        folds=list(cv.split(np.zeros(len(tr)),y[tr]))
        mode='deduplicated_image_level_split_NOT_patient_independent'
    if set(y[tr])!={0,1,2} or set(y[te])!={0,1,2}:
        raise ValueError('Every partition must contain all three classes.')
    for ftr,fva in folds:
        if set(y[tr][ftr])!={0,1,2} or set(y[tr][fva])!={0,1,2}:
            raise ValueError('Every CV training and validation fold must contain all classes.')
        if groups is not None and set(groups[tr][ftr]) & set(groups[tr][fva]):
            raise AssertionError('Patient overlap in CV')
    if groups is not None and set(groups[tr]) & set(groups[te]):
        raise AssertionError('Patient overlap in holdout')
    return np.asarray(tr),np.asarray(te),folds,groups,mode

def apply_smote(X,y,k_neighbors=5,random_state=RANDOM_STATE):
    """Interpolate ONLY a supplied training partition; never receives holdout rows."""
    rng=np.random.RandomState(random_state)
    classes,counts=np.unique(y,return_counts=True)
    maximum=int(counts.max())
    parts=[X]
    labels=[y]
    for cls,count in zip(classes,counts):
        needed=maximum-int(count)
        if not needed:
            continue
        subset=X[y==cls]
        if len(subset)<2:
            raise ValueError('SMOTE requires at least two training samples per minority class.')
        k=min(k_neighbors,len(subset)-1)
        neighbors=NearestNeighbors(n_neighbors=k+1).fit(subset).kneighbors(subset,return_distance=False)
        synthetic=[]
        for _ in range(needed):
            anchor=int(rng.randint(len(subset)))
            choices=neighbors[anchor][neighbors[anchor]!=anchor]
            other=int(rng.choice(choices))
            synthetic.append(subset[anchor]+rng.rand()*(subset[other]-subset[anchor]))
        parts.append(np.asarray(synthetic))
        labels.append(np.full(needed,cls,dtype=y.dtype))
    return np.vstack(parts),np.concatenate(labels)

def model_configs():
    return {
        'Gaussian Naive Bayes':(GaussianNB(),{'var_smoothing':[1e-9,1e-7,1e-5]}),
        'Logistic Regression':(LogisticRegression(solver='saga',max_iter=20000,random_state=RANDOM_STATE),{'C':[.1,1.,10.],'l1_ratio':[0.,1.]}),
        'KNN':(KNeighborsClassifier(),{'n_neighbors':[3,5,7,9],'weights':['uniform','distance']}),
        'Decision Tree':(DecisionTreeClassifier(random_state=RANDOM_STATE),{'criterion':['gini','entropy'],'max_depth':[5,10,None]}),
        'Random Forest':(RandomForestClassifier(random_state=RANDOM_STATE,n_jobs=2),{'n_estimators':[100,200],'max_depth':[10,None]}),
        'AdaBoost':(AdaBoostClassifier(random_state=RANDOM_STATE),{'n_estimators':[50,100],'learning_rate':[.5,1.]}),
        'Gradient Boosting':(GradientBoostingClassifier(random_state=RANDOM_STATE),{'n_estimators':[100],'learning_rate':[.05,.1],'max_depth':[2,3]}),
        'SVM':(SVC(probability=False,random_state=RANDOM_STATE),[{'C':[1.,10.,50.],'kernel':['rbf'],'gamma':['scale','auto']},{'C':[1.,10.,50.],'kernel':['linear'],'gamma':['scale']}]),
    }

def prepare_fold(X,y,tr,va,scaled=True,smote=True,selector=None):
    a,b=X[tr],X[va]
    ya=y[tr]
    if scaled:
        scaler=StandardScaler().fit(a)
        a,b=scaler.transform(a),scaler.transform(b)
    if smote:
        a,ya=apply_smote(a,ya)
    if selector=='l1':
        sel=SelectFromModel(LogisticRegression(solver='saga',l1_ratio=1.,C=1.,max_iter=5000,random_state=RANDOM_STATE)).fit(a,ya)
        a,b=sel.transform(a),sel.transform(b)
    elif selector=='pca':
        sel=PCA(n_components=.95,svd_solver='full').fit(a)
        a,b=sel.transform(a),sel.transform(b)
    return a,ya,b,y[va]

