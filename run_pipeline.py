"""Train two binary models selected by TRAIN-only CV, then evaluate the cascade.

Stage 1: Normal (0) vs Abnormal (1 = Benign OR Malignant).
Stage 2: Benign (1) vs Malignant (2), trained ONLY on abnormal TRAIN rows.
The fixed holdout evaluates the routed pipeline, including gate errors.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import importlib.metadata
import platform
import time
import warnings
import uuid
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
from config import ROOT,DATA_DIR,RESULTS_DIR,MODEL_PATH,CLASS_NAMES,RANDOM_STATE
from features import FEATURE_VERSION
from training_utils import (dump_json,json_params,load_manifest,load_features,
    make_split,apply_smote,model_configs,prepare_fold)
from predict import routed_predict,stage_predict

def metrics(y,pred,labels,names,proba=None):
    result={'Accuracy':float(accuracy_score(y,pred)),
        'Macro Precision':float(precision_score(y,pred,labels=labels,average='macro',zero_division=0)),
        'Macro Recall':float(recall_score(y,pred,labels=labels,average='macro',zero_division=0)),
        'Macro F1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0))}
    for name,value in zip(names,recall_score(y,pred,labels=labels,average=None,zero_division=0)):
        result[f'Recall ({name})']=float(value)
    if proba is not None and len(labels)==2:
        result['ROC-AUC (positive class)']=float(roc_auc_score(np.asarray(y)==labels[1],proba[:,1]))
    return result

def select_stage(X,y,folds,stage_id,results):
    fold_data=[prepare_fold(X,y,a,b) for a,b in folds]
    grid_rows=[]
    selection=[]
    for name,(base,grid) in model_configs().items():
        print(f'{stage_id} CV: {name}',flush=True)
        best=None
        for params in ParameterGrid(grid):
            scores=[]
            for a,ya,b,yb in fold_data:
                clf=clone(base).set_params(**params).fit(a,ya)
                scores.append(float(f1_score(yb,clf.predict(b),average='macro',zero_division=0)))
            row={'Model':name,'Params':json_params(params),
                'CV Macro F1 Mean':float(np.mean(scores)),
                'CV Macro F1 Std':float(np.std(scores,ddof=1)),
                **{f'Fold {i+1}':s for i,s in enumerate(scores)}}
            grid_rows.append(row)
            if best is None or row['CV Macro F1 Mean']>best['CV Macro F1 Mean']:
                best=row.copy()
        selection.append(best)
        pd.DataFrame(grid_rows).to_csv(results/f'{stage_id}_cv_grid_results.csv',index=False)
        print(f"  macro-F1={best['CV Macro F1 Mean']:.4f}; {best['Params']}",flush=True)
    ranked=pd.DataFrame(selection).sort_values('CV Macro F1 Mean',ascending=False,kind='stable').reset_index(drop=True)
    ranked['CV Rank']=np.arange(1,len(ranked)+1)
    ranked.to_csv(results/f'{stage_id}_cv_selection.csv',index=False)
    row=ranked.iloc[0]
    return {'selected_model':row['Model'],'selected_params':json.loads(row['Params']),
        'cv_macro_f1_mean':float(row['CV Macro F1 Mean']),
        'cv_macro_f1_std':float(row['CV Macro F1 Std'])}

def fit_stage(X,y,choice,ids,labels,names):
    scaler=StandardScaler().fit(X)
    a,ya=apply_smote(scaler.transform(X),y)
    model=clone(model_configs()[choice['selected_model']][0]).set_params(**choice['selected_params'])
    if isinstance(model,SVC):
        model.set_params(probability=True)
    model.fit(a,ya)
    return {**choice,'scaler':scaler,'model':model,'labels':labels,'class_names':names,
        'train_image_ids':list(ids),'original_training_counts':{str(c):int(sum(y==c)) for c in labels},
        'resampled_training_counts':{str(c):int(sum(ya==c)) for c in labels}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DATA_DIR)
    parser.add_argument('--results',type=Path,default=RESULTS_DIR)
    parser.add_argument('--model-output',type=Path,default=MODEL_PATH)
    parser.add_argument('--patient-map',type=Path)
    parser.add_argument('--reextract',action='store_true')
    args=parser.parse_args()
    start=time.time()
    run_id=str(uuid.uuid4())
    started_utc=datetime.now(timezone.utc).isoformat()
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['run_pipeline.py','training_utils.py','features.py','predict.py','config.py','requirements-lock.txt']}
    print(f'RUN ID: {run_id}\nStarted UTC: {started_utc}\nRe-extract from images: {args.reextract}',flush=True)
    results=args.results.resolve()
    results.mkdir(parents=True,exist_ok=True)
    meta=load_manifest(args.dataset)
    tr,te,folds,groups,mode=make_split(meta,args.patient_map)
    split=meta.copy()
    split['split']='train'
    split.loc[te,'split']='test'
    split['cv_validation_fold']=-1
    for fold,(_,va) in enumerate(folds):
        split.loc[tr[va],'cv_validation_fold']=fold
    if groups is not None:
        split['patient_id']=groups
    split['stage1_label']=(split['label']>0).astype(int)
    split['stage2_eligible']=split['label']>0
    split.to_csv(results/'split_manifest.csv',index=False,encoding='utf-8-sig')
    X,cols=load_features(meta,args.dataset,results,args.reextract)
    y=meta['label'].to_numpy(dtype=int)
    Xtr,ytr=X[tr],y[tr]
    eligible=np.flatnonzero(ytr>0)
    # Filter the SAME folds, retaining patient boundaries when a map is supplied.
    local={int(original):i for i,original in enumerate(eligible)}
    folds2=[(np.array([local[int(i)] for i in a if i in local]),
             np.array([local[int(i)] for i in b if i in local])) for a,b in folds]
    print(f'Train={len(tr)}; holdout={len(te)}; stage2 train={len(eligible)}; {mode}',flush=True)
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
        warnings.simplefilter('always')
        choice1=select_stage(Xtr,(ytr>0).astype(int),folds,'stage1',results)
        choice2=select_stage(Xtr[eligible],ytr[eligible],folds2,'stage2',results)
        decision={'stage1':choice1,'stage2':choice2,'selected_before_holdout':True,
            'test_evaluation_started':False,'seed':RANDOM_STATE,
            'criterion':'Per-stage highest TRAIN-only 5-fold CV macro-F1; fixed estimator.predict gate. No test tuning or joint hyperparameter search.',
            'evaluation_mode':mode}
        dump_json(results/'selection_decision.json',decision)
        print(f'SELECTED BEFORE HOLDOUT: {choice1} / {choice2}',flush=True)
        stage1=fit_stage(Xtr,(ytr>0).astype(int),choice1,meta.iloc[tr]['image_id'],[0,1],['Normal','Abnormal'])
        stage2=fit_stage(Xtr[eligible],ytr[eligible],choice2,meta.iloc[tr[eligible]]['image_id'],[1,2],['Benign','Malignant'])
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib','seaborn','Pillow','joblib','threadpoolctl']}
        bundle={'schema_version':3,'architecture':'binary_cascade','feature_version':FEATURE_VERSION,
            'stage1':stage1,'stage2':stage2,'feature_cols':cols,'class_names':CLASS_NAMES,
            'selected_model':f"Step 1: {choice1['selected_model']} -> Step 2: {choice2['selected_model']}",
            'versions':versions,'run_id':run_id,'trained_started_utc':started_utc,
            'train_image_ids':meta.iloc[tr]['image_id'].tolist(),
            'test_image_ids':meta.iloc[te]['image_id'].tolist(),'evaluation_mode':mode,'seed':RANDOM_STATE}
        # No holdout predictions until BOTH choices and fits have been frozen.
        decision['test_evaluation_started']=True
        dump_json(results/'selection_decision.json',decision)
        final,p1,s1,s2=routed_predict(X[te],bundle)
        yt=y[te]
        component1=metrics((yt>0).astype(int),p1,[0,1],['Normal','Abnormal'],s1)
        true_abnormal=np.flatnonzero(yt>0)
        oracle2,oracle_scores=stage_predict(X[te[true_abnormal]],stage2)
        component2=metrics(yt[true_abnormal],oracle2,[1,2],['Benign','Malignant'],oracle_scores)
        final_metrics=metrics(yt,final,[0,1,2],CLASS_NAMES)
        bundle['test_metrics']=final_metrics
        bundle['stage1_test_metrics']=component1
        bundle['stage2_true_abnormal_test_metrics']=component2
        args.model_output.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(bundle,args.model_output,compress=3)
        rows=[]
        for i,idx in enumerate(te):
            rows.append({'image_id':meta.iloc[idx]['image_id'],'relative_path':meta.iloc[idx]['relative_path'],
                'true_label':int(yt[i]),'true_name':CLASS_NAMES[yt[i]],
                'stage1_prediction':int(p1[i]),'stage1_name':['Normal','Abnormal'][p1[i]],
                'stage1_prob_Normal':float(s1[i,0]),'stage1_prob_Abnormal':float(s1[i,1]),
                'stage2_executed':bool(p1[i]==1),
                'stage2_prob_Benign':float(s2[i,0]) if p1[i] else None,
                'stage2_prob_Malignant':float(s2[i,1]) if p1[i] else None,
                'predicted_label':int(final[i]),'predicted_name':CLASS_NAMES[final[i]],
                'correct':bool(final[i]==yt[i])})
        pd.DataFrame(rows).to_csv(results/'test_predictions.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame({'image_id':meta.iloc[te[true_abnormal]]['image_id'].to_numpy(),
            'true_label':yt[true_abnormal],'predicted_label':oracle2,
            'prob_Benign':oracle_scores[:,0],'prob_Malignant':oracle_scores[:,1]}).to_csv(results/'stage2_true_abnormal_predictions.csv',index=False)
        dump_json(results/'classification_report.json',classification_report(yt,final,labels=[0,1,2],target_names=CLASS_NAMES,output_dict=True,zero_division=0))
        dump_json(results/'confusion_matrix.json',{'labels':CLASS_NAMES,'matrix':confusion_matrix(yt,final,labels=[0,1,2]).tolist()})
        stage_metrics={'stage1':{'population':'ALL holdout images','n':len(te),'metrics':component1,
            'labels':['Normal','Abnormal'],'matrix':confusion_matrix(yt>0,p1,labels=[0,1]).tolist()},
            'stage2_true_abnormal':{'population':'TRUE abnormal holdout only; diagnostic component analysis, bypassing gate; NOT end-to-end accuracy',
            'n':len(true_abnormal),'metrics':component2,'labels':['Benign','Malignant'],
            'matrix':confusion_matrix(yt[true_abnormal],oracle2,labels=[1,2]).tolist()},
            'pipeline':{'population':'ALL holdout, conditional stage2, gate errors retained','n':len(te),'metrics':final_metrics},
            'routing':{'stage2_executed':int(sum(p1==1)),'stage2_skipped':int(sum(p1==0)),
                'true_abnormal_missed_at_gate':int(sum((yt>0)&(p1==0))),
                'benign_missed_at_gate':int(sum((yt==1)&(p1==0))),
                'malignant_missed_at_gate':int(sum((yt==2)&(p1==0))),
                'normal_sent_to_stage2':int(sum((yt==0)&(p1==1)))}}
        dump_json(results/'stage_metrics.json',stage_metrics)
        pd.DataFrame([{'Evaluation':'Stage 1 / all holdout','N':len(te),**component1},
            {'Evaluation':'Stage 2 / true abnormal holdout (component only)','N':len(true_abnormal),**component2},
            {'Evaluation':'Full conditional pipeline / all holdout','N':len(te),**final_metrics}]).to_csv(results/'results_summary.csv',index=False)
        majority=int(np.bincount(ytr).argmax())
        dump_json(results/'majority_baseline.json',metrics(yt,np.full(len(te),majority),[0,1,2],CLASS_NAMES))
        run={'architecture':'binary_cascade','workflow_version':3,'ui_version':5,'run_id':run_id,
            'started_utc':started_utc,'training_and_evaluation_finished_utc':datetime.now(timezone.utc).isoformat(),
            'raw_features_reextracted':bool(args.reextract),
            'source_sha256':source_hashes,
            'input_manifest_sha256':hashlib.sha256((args.dataset/'manifest.csv').read_bytes()).hexdigest(),
            'cv_configurations_per_stage':sum(len(list(ParameterGrid(grid))) for _,grid in model_configs().values()),
            'cv_total_fits':sum(len(list(ParameterGrid(grid))) for _,grid in model_configs().values())*len(folds)*2,
            'display_scores':{'formula':['P1(Normal)','P1(Abnormal)*P2(Benign)','P1(Abnormal)*P2(Malignant)'],
                'stage2_scored_for_all_images':True,'final_decision_rule_unchanged':True,'clinically_calibrated':False},
            'seed':RANDOM_STATE,'feature_version':FEATURE_VERSION,
            'features':len(cols),'unique_images':len(meta),'train_images':len(tr),'test_images':len(te),
            'class_counts':meta['label_name'].value_counts().to_dict(),
            'train_class_counts':meta.iloc[tr]['label_name'].value_counts().to_dict(),
            'test_class_counts':meta.iloc[te]['label_name'].value_counts().to_dict(),
            'cv_folds':5,'evaluation_mode':mode,'patient_ids_available':groups is not None,'exact_duplicate_overlap':0,
            'selection':bundle['selected_model'],'stage1_selection':choice1,'stage2_selection':choice2,
            'stage1_train_images':len(tr),'stage2_train_images':len(eligible),'test_metrics':final_metrics,
            'versions':versions,'python_version':platform.python_version(),'training_seconds':round(time.time()-start,2),
            'limitations':['Internal image-level holdout; patient independence is NOT established without a verified map.',
                'Image/case labels are not individual nodule diagnoses; body mask is not nodule segmentation.',
                'A gate false negative cannot be recovered by stage 2.',
                'Component stage2 metrics on true abnormal images bypass the gate and must not be presented as pipeline performance.',
                'Model scores after SMOTE are not clinically calibrated; SVC predict and probability argmax may differ.',
                'Experimental candidate boxes are untrained and unvalidated, not nodule detections.']}
        dump_json(results/'run_metadata.json',run)
        warning_counts={}
        for warning in caught:
            key=f'{warning.category.__name__}: {warning.message}'
            warning_counts[key]=warning_counts.get(key,0)+1
        dump_json(results/'training_warnings.json',warning_counts)
    from export_results import export_results
    export_results(results,bundle,args.model_output)
    print(f'DONE: pipeline accuracy={final_metrics["Accuracy"]:.4f}; macro-F1={final_metrics["Macro F1"]:.4f}; {time.time()-start:.1f}s',flush=True)

if __name__=='__main__':
    main()
