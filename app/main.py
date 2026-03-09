import json
from fastapi import FastAPI, Depends, Query
from sqlalchemy.orm import Session
from app.database import SessionLocal, PredictionLog
from app.pipeline import MLPipeline

app = FastAPI(title="Infrigement API")
pipeline = MLPipeline()

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

@app.post("/predict")
def predict(title: str, db: Session = Depends(get_db)):
    '''Main inference endpoint. Executes classification pipeline,logs results to SQLite 
    and returns probability scores & top-k matches.'''
    is_asset, score, top_k, suspicion = pipeline.run(title)

    log = PredictionLog(
        title=title, is_asset=is_asset,
        similarity_score=score, suspicion_flag=suspicion,
        top_k_json=json.dumps(top_k)
    )
    db.add(log)
    db.commit()

    return {
        "classification": {"is_asset": is_asset, "suspicion_flag": suspicion},
        "similarity": {"max_score": score, "top_3_matches": top_k}
    }

@app.get("/filter")
def filter_history(threshold: float, stage: int, db: Session = Depends(get_db)):
    '''Return listings that are above the threshold. If the user enters 2 in the stage section, filter for assets only.'''
    query = db.query(PredictionLog).filter(PredictionLog.similarity_score >= threshold)
    if stage == 2:
        query = query.filter(PredictionLog.is_asset == True)
    
    results = query.all()
    return [{"title": r.title, "is_asset": r.is_asset, "score": r.similarity_score, "top_k": r.top_k,"suspicion": r.suspicion_flag} for r in results]
#endpoint3
@app.get("/history")
def get_history(n: int = 10, db: Session = Depends(get_db)):
    '''Return the N analyzed listing'''
    logs = db.query(PredictionLog).order_by(PredictionLog.id.desc()).limit(n).all()
    return [{"title": l.title, "is_asset": l.is_asset, "score": l.similarity_score,"top_k": l.top_k,"suspicion": l.suspicion_flag} for l in logs]

#Enpoint4
@app.get("/metadata")
def metadata():
    '''Return the metada related to de models, the input data to train the models and metrics that where run in the test set'''
    return {
        "models_and_embeddings": {
            "embeddings_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "stage1_path": "models/best_model_stage1.pth",
            "scalers_stage1_path": "models/scaler_nn.joblib",
            "stage2_path": "models/stage2_xgboost.pkl",
            "scalers_stage2_path": "models/scaler_stage2.joblib"
        },
        "training_data": {
            "stage1": {
                "train": "data/train_master.parquet",  
                "val": "data/val_master.parquet",
                "test": "data/test_master.parquet"
            },
            "stage2": "The same paths of stage 1 without take into account asset_discarded titles",
            "knowledge_base": "train_master.parquet + val_master.parquet"
        },
        "evaluation_metrics_test_set": {
            "stage1_asset_classifier": {
                "precision_discarded(0)": 0.75,
                "recall_discarded(0)": 0.36,
                "f1_discarded(0)": 0.48,
                "precision_discarded(1)": 0.92,
                "recall_discarded(1)": 0.98,
                "f1_discarded(1)": 0.95
            },
            "stage2_suspicion_scorer": {
                "precision_Legal(0)": 0.53,
                "recall_Legal(0)": 0.62,
                "f1_Legal(0)": 0.57,
                "precision_Suspicious(1)": 0.87,
                "recall_Suspicious(1)": 0.81,
                "f1_Suspicious(1)": 0.84
            }
        },
        "notes": "Evaluation metrics calculated on the unseen test_master.parquet split."
    }