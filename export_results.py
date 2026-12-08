"""Validate saved experiment results and export score tables and figures."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import numpy as np
import pandas as pd
from config import ROOT,RESULTS_DIR,MODEL_PATH,CLASS_NAMES
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,accuracy_score,f1_score,confusion_matrix
from training_utils import dump_json
from predict import load_bundle,stage_probabilities,combine_display_scores

def export_results(results=RESULTS_DIR,bundle=None,model_path=MODEL_PATH):
    results=Path(results)
    load=lambda name:json.loads((results/name).read_text(encoding='utf-8'))
    run=load('run_metadata.json')
    stages=load('stage_metrics.json')
    matrix=load('confusion_matrix.json')
    predictions=pd.read_csv(results/'test_predictions.csv')
    if bundle is None:bundle=load_bundle()
    if not run.get('run_id') or run['run_id']!=bundle.get('run_id'):
        raise ValueError('Results export needs matching training metadata and model run IDs.')
    # Reconstruct headline values from the new per-image predictions.
    computed_accuracy=accuracy_score(predictions.true_label,predictions.predicted_label)
    computed_f1=f1_score(predictions.true_label,predictions.predicted_label,average='macro')
    if not np.isclose(computed_accuracy,run['test_metrics']['Accuracy']) or not np.isclose(computed_f1,run['test_metrics']['Macro F1']):
        raise ValueError('Experiment metrics do not agree with this run predictions.')
    if confusion_matrix(predictions.true_label,predictions.predicted_label,labels=[0,1,2]).tolist()!=matrix['matrix']:
        raise ValueError('Confusion matrix does not agree with this run predictions.')
    provenance={'run_id':run['run_id'],'results_exported_utc':datetime.now(timezone.utc).isoformat(),
        'raw_features_reextracted':run['raw_features_reextracted'],
        'training_started_utc':run['started_utc'],'training_finished_utc':run['training_and_evaluation_finished_utc'],
        'export_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'model_sha256':hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        'metrics_reconstructed_from_prediction_rows':True,
        'inputs_sha256':{name:hashlib.sha256((results/name).read_bytes()).hexdigest() for name in
            ['run_metadata.json','test_predictions.csv','stage_metrics.json','confusion_matrix.json',
             'stage1_cv_selection.csv','stage2_cv_selection.csv','stage1_cv_grid_results.csv','stage2_cv_grid_results.csv','features.csv','split_manifest.csv']}}
    dump_json(results/'results_provenance.json',provenance)
    features=pd.read_csv(results/'features.csv').set_index('image_id')
    values=features.loc[predictions['image_id'],bundle['feature_cols']].to_numpy()
    a=stage_probabilities(values,bundle['stage1'])
    b=stage_probabilities(values,bundle['stage2'])
    display=combine_display_scores(a,b)
    display_frame=predictions[['image_id','relative_path','true_name','predicted_name']].copy()
    display_frame['stage2_used_for_decision']=predictions['stage2_executed']
    for i,name in enumerate(CLASS_NAMES):display_frame[f'display_score_{name}']=display[:,i]
    display_frame.to_csv(results/'display_scores.csv',index=False,encoding='utf-8-sig')
    figures=results/'figures'
    figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for ax,title,labels,cm in [(axes[0],f"Step 1 / all {len(predictions)} holdout images",stages['stage1']['labels'],stages['stage1']['matrix']),
        (axes[1],'Step 2 / true abnormal only\n(component evaluation; gate bypassed)',stages['stage2_true_abnormal']['labels'],stages['stage2_true_abnormal']['matrix']),
        (axes[2],f"Full cascade / all {len(predictions)} holdout images",matrix['labels'],matrix['matrix'])]:
        cm=np.asarray(cm)
        ax.imshow(cm,cmap='Blues',vmin=0)
        ax.set_xticks(range(len(labels)),labels,rotation=18)
        ax.set_yticks(range(len(labels)),labels)
        ax.set_xlabel('Predicted label');ax.set_ylabel('True label');ax.set_title(title,fontsize=10)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout();fig.savefig(figures/'fig3_confusion_matrix.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for i in range(2):
        cv=pd.read_csv(results/f'stage{i+1}_cv_selection.csv').iloc[::-1]
        axes[i].barh(cv['Model'],cv['CV Macro F1 Mean'],xerr=cv['CV Macro F1 Std'],color='#167a8d',capsize=3)
        axes[i].set_xlim(0,1.02);axes[i].set_xlabel('Train 5-fold CV macro-F1 (mean +/- sample SD)')
        axes[i].set_title(f'Step {i+1}: selected by train CV only')
    fig.tight_layout();fig.savefig(figures/'fig_cv_comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    p2=pd.read_csv(results/'stage2_true_abnormal_predictions.csv')
    for truth,score,label in [(predictions['true_label']>0,predictions['stage1_prob_Abnormal'],'Step 1: Abnormal / all holdout'),
        (p2['true_label']==2,p2['prob_Malignant'],'Step 2: Malignant / true abnormal only')]:
        fpr,tpr,_=roc_curve(truth,score)
        ax.plot(fpr,tpr,label=label)
    ax.plot([0,1],[0,1],'k--',alpha=.4);ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Component ROC curves (different evaluation populations)')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figures/'fig_component_roc.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    export_results()
