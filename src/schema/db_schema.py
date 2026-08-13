import datetime
from sqlalchemy import Column, Integer, String, DateTime
from src.database.db import Base

class GeneralQuery(Base):
    __tablename__ = "General_Query"
    # THIS must exist for row.id to work
    id = Column(Integer, primary_key=True, index=True)
    # THIS is the crucial part: primary_key=True must be present
    #user_id = Column(Integer, primary_key=True, index=True) 
    
    stock = Column(String, index=True)
    input_query = Column(String)
    category = Column(String, index=True)
    date = Column(DateTime, default=datetime.datetime.utcnow)
    email = Column(String, index=True)
    status = Column(String, default="pending")
    output_query = Column(String, nullable=True)

