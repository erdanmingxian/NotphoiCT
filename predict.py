"""Conditional final decision; both models are scored for three-class display."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import sys
import joblib
import numpy as np
from config import MODEL_PATH, CLASS_NAMES
from features import FEATURE_VERSION, extract_all_features

def load_bundle(model_path=MODEL_PATH):
    if not Path(model_path).is_file():
        raise FileNotFoundError('Model not found. Run python run_pipeline.py first.')
    bundle=joblib.load(model_path)
    if bundle.get('schema_version')!=3 or bundle.get('architecture')!='binary_cascade' or bundle.get('feature_version')!=FEATURE_VERSION:
        raise ValueError('Can goi mo hinh phan tang v3. Khong tron voi model 3 lop cu.')
    expected=bundle['versions']['scikit-learn']
    actual=importlib.metadata.version('scikit-learn')
    if expected!=actual:
        raise RuntimeError(f'Model requires scikit-learn {expected}; installed {actual}. Install requirements-lock.txt.')
    return bundle

def stage_predict(values,stage):
    transformed=stage['scaler'].transform(values)
    model=stage['model']
    pred=model.predict(transformed).astype(int)
    order=[list(model.classes_).index(c) for c in stage['labels']]
    return pred,model.predict_proba(transformed)[:,order]

def stage_probabilities(values,stage):
    """Score without making a branch decision (also used for Normal display)."""
    transformed=stage['scaler'].transform(values)
    model=stage['model']
    order=[list(model.classes_).index(c) for c in stage['labels']]
    return model.predict_proba(transformed)[:,order]

def combine_display_scores(stage1_scores,stage2_scores):
    """P(N), P(A)*P(B|A), P(A)*P(M|A); uncalibrated display scores."""
    a=np.asarray(stage1_scores,dtype=float)
    b=np.asarray(stage2_scores,dtype=float)
    combined=np.column_stack([a[:,0],a[:,1]*b[:,0],a[:,1]*b[:,1]])
    if not np.isfinite(combined).all() or not np.allclose(combined.sum(axis=1),1.,atol=1e-8):
        raise ValueError('Invalid combined model scores.')
    return combined

def routed_predict(values,bundle):
    values=np.asarray(values,dtype=float)
    p1,s1=stage_predict(values,bundle['stage1'])
    routed=np.flatnonzero(p1==1)
    final=np.zeros(len(values),dtype=int)
    s2=np.full((len(values),2),np.nan)
    if len(routed):
        p2,score=stage_predict(values[routed],bundle['stage2'])
        final[routed]=p2
        s2[routed]=score
    return final,p1,s1,s2

def predict_image(path,bundle=None):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Image not found: {path}')
    if bundle is None:
        bundle=load_bundle()
    feats=extract_all_features(path)
    columns=bundle['feature_cols']
    if set(feats)!=set(columns):
        raise ValueError('Extracted feature names differ from training schema.')
    values=np.array([[feats[c] for c in columns]],dtype=float)
    final,p1,s1,s2=routed_predict(values,bundle)
    abnormal=bool(p1[0]==1)
    stage1={'prediction':'Abnormal' if abnormal else 'Normal',
        'label_vi':'Bất thường' if abnormal else 'Bình thường',
        'model':bundle['stage1']['selected_model'],
        'probabilities':{'Normal':float(s1[0,0]),'Abnormal':float(s1[0,1])}}
    stage2=None
    if abnormal:
        stage2={'prediction':CLASS_NAMES[final[0]],
            'label_vi':'Lành tính' if final[0]==1 else 'Ác tính',
            'model':bundle['stage2']['selected_model'],
            'probabilities':{'Benign':float(s2[0,0]),'Malignant':float(s2[0,1])}}
    # User requested all three displayed scores, even when the gate says Normal.
    # In that branch, score stage 2 ONLY; its label never changes the decision.
    display2=s2 if abnormal else stage_probabilities(values,bundle['stage2'])
    combined=combine_display_scores(s1,display2)[0]
    return {'image':path.name,'architecture':'binary_cascade','workflow_version':5,
        'prediction':CLASS_NAMES[final[0]],'label_index':int(final[0]),
        'label_vi':['Bình thường','Lành tính','Ác tính'][final[0]],
        'model':bundle['selected_model'],'stage1':stage1,'stage2':stage2,
        'stage2_executed':True,'stage2_used_for_decision':abnormal,
        'stage2_scoring_only':not abnormal,
        'probabilities':{name:float(score) for name,score in zip(CLASS_NAMES,combined)},
        'stage2_display_probabilities':{'Benign':float(display2[0,0]),'Malignant':float(display2[0,1])},
        'routing_rule':'Stage 2 decides the final label only after Abnormal. Both models are scored for the three displayed rates.',
        'scope':'Phân loại toàn ảnh CT theo nhãn bộ dữ liệu; chưa chẩn đoán hoặc phân loại từng nốt phổi.',
        'score_note':'Tỷ lệ tổng hợp: Normal=P1(Normal), Benign=P1(Abnormal)*P2(Benign), Malignant=P1(Abnormal)*P2(Malignant). Đây là điểm mô hình sau SMOTE chưa hiệu chuẩn lâm sàng. Nhãn cuối theo luật phân tầng với model.predict, có thể khác argmax tỷ lệ.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--model',type=Path,default=MODEL_PATH)
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    try:
        result=predict_image(args.image,load_bundle(args.model))
    except Exception as exc:
        print(f'Error: {exc}',file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    else:
        print(f"Step 1: {result['stage1']['prediction']}")
        print(f"Step 2: {result['stage2']['prediction'] if result['stage2'] else 'Skipped (Normal)'}")
        print(f"Final: {result['prediction']}\n{result['scope']}")
    return 0

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
