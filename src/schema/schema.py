import datetime
from pydantic import BaseModel, EmailStr
from typing import Optional

# 1. The Blueprint: ONLY fields the user/client provides
class GeneralQueryBase(BaseModel):
    id: int
    stock: str
    input_query: str
    category: str
    email: EmailStr

# 2. The Input Schema: Used for your @app.post() endpoints
class GeneralQueryCreate(GeneralQueryBase):
    pass

# 3. The Output Schema: Used in response_model=GeneralQueryResponse
class GeneralQueryResponse(GeneralQueryBase):
      
    date: datetime.datetime
    status: str
    output_query: Optional[str] = None  # Fixed: Proper optional typing

    # This tells Pydantic to read the SQLAlchemy database object safely
    class Config:
        from_attributes = True