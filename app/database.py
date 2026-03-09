import json
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "sqlite:///./metadata.db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String)
    is_asset = Column(Boolean)#Flag that represent the prediction og the stage1 model
    similarity_score = Column(Float)#the max similar score
    suspicion_flag = Column(Boolean,nullable=True)# Flag that represent the prediction of the stage2 model
    top_k_json = Column(String) # here I save as a jason the first 3 similar titles

    @property
    def top_k(self):
        return json.loads(self.top_k_json) if self.top_k_json else []

Base.metadata.create_all(bind=engine)