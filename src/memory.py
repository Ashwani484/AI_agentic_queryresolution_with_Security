import difflib
import json
import asyncio
from datetime import datetime
import redis.asyncio as aioredis
from sentence_transformers import SentenceTransformer
from src.config import Config

model = SentenceTransformer("all-MiniLM-L6-v2")


import datetime
from sqlalchemy import Column, Integer, String, JSON, DateTime, ForeignKey
from src.database.db import Base

class LongTermMemory(Base):
    __tablename__ = "Long_Term_Memory"
    
    id = Column(Integer, primary_key=True, index=True)
    
    # Links the memory to a specific user across different sessions/threads
    user_id = Column(Integer, index=True) 
    
    # Categorizes the memory (e.g., "stock_analysis", "user_preferences")
    memory_type = Column(String, index=True) 
    
    # The actual facts or historical data extracted by your agents
    memory_data = Column(JSON) 
    
    updated_at = Column(
        DateTime, 
        default=datetime.datetime.utcnow, 
        onupdate=datetime.datetime.utcnow
    )




