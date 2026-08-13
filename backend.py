from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from src.schema.schema import GeneralQueryCreate, GeneralQueryResponse
from src.database.db import SessionLocal, engine, Base
from src.schema.db_schema import GeneralQuery
import uvicorn

app = FastAPI()

# This command tells SQLAlchemy to create the tables in the SQLite database
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/create_query/", response_model=GeneralQueryResponse)
async def create_query(query: GeneralQueryCreate, db: Session = Depends(get_db)):
    # Unpack the Pydantic model directly into the SQLAlchemy model
    # Note: Use query.model_dump() if you are using Pydantic v2
    db_query = GeneralQuery(**query.model_dump()) 
    
    db.add(db_query)
    db.commit()
    db.refresh(db_query)
    
    return db_query

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

