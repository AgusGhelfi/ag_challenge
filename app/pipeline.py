import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import regex as re
import joblib
from sentence_transformers import SentenceTransformer
import torch.nn as nn
class Stage1Model(nn.Module):
    def __init__(self, input_dim):
        super(Stage1Model, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        
    def forward(self, x):
        return self.net(x)
    
class MLPipeline:
    def __init__(self):
        self.device = torch.device("cpu")
        self.embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        df_train = pd.read_parquet('data/train_master.parquet')
        df_val = pd.read_parquet('data/val_master.parquet')
        self.ref_df = pd.concat([df_train, df_val]).reset_index(drop=True)
        self.ref_embeddings = np.stack(self.ref_df['embedding'].values)

        self.scaler = joblib.load('models/scaler_nn.joblib')
        self.model_s1 = Stage1Model(input_dim=385)
        self.model_s1.load_state_dict(torch.load('models/best_model_stage1.pth'))
        self.model_s1.eval()

        self.scaler_s2 = joblib.load('models/scaler_stage2.joblib')
        self.model_s2 = joblib.load('models/stage2_xgboost.pkl')
    
    def count_special_chars(self, text):
        """Counts non-alphanumeric and non-whitespace characters"""
        specials = re.findall(r'[^\p{L}\p{N}\s]', str(text))
        return len(specials)

    def get_caps_ratio(self,text):
        """Calculates the ratio of uppercase letters relative to total string length"""
        if not text: return 0
        caps = sum(1 for c in text if c.isupper())
        return caps / len(text)
    
    def run(self, title: str):
        current_emb = self.embedder.encode([title])
        count = self.count_special_chars(title)
        spec_char = np.array([[count]])
        X_raw = np.hstack((current_emb, spec_char))
        X_scaled = self.scaler.transform(X_raw)
        
        # --- STAGE 1---
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            prob = self.model_s1(X_tensor).item()
        is_asset = prob >= 0.5

        # --- SIMILITUD (Top-3) ---
        norm_ref = np.linalg.norm(self.ref_embeddings, axis=1)
        norm_new = np.linalg.norm(current_emb)
        sims = np.dot(self.ref_embeddings, current_emb.T).flatten() / (norm_ref * norm_new)
        
        top_idx = np.argsort(sims)[-3:][::-1]
        top_k = [{"title": self.ref_df.iloc[i]['title'], "score": float(sims[i])} for i in top_idx]

        # --- STAGE 2 only run if it iis an asset---
        suspicion_flag = None
        if is_asset:
            title_len = len(title)
            caps_ratio = self.get_caps_ratio(title)
            
            X_meta_s2 = np.array([[count, title_len, caps_ratio]]) # 3 extra features apart from the embeddings
            X_full_s2 = np.hstack((current_emb, X_meta_s2))
            X_s2_scaled = self.scaler_s2.transform(X_full_s2)
            suspicion_flag = bool(self.model_s2.predict(X_s2_scaled)[0])


        return is_asset, float(sims[top_idx[0]]), top_k, suspicion_flag