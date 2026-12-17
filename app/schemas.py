from typing import Literal

from pydantic import BaseModel, Field

NeighborhoodName = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards",
    "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NPkVill", "NWAmes", "NoRidge",
    "NridgHt", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]


class HouseFeatures(BaseModel):
    OverallQual: int = Field(ge=1, le=10, examples=[7])
    GrLivArea: int = Field(gt=0, le=10000, examples=[1710])
    GarageCars: int = Field(ge=0, le=10, examples=[2])
    TotalBsmtSF: int = Field(ge=0, le=10000, examples=[856])
    FullBath: int = Field(ge=0, le=10, examples=[2])
    YearBuilt: int = Field(ge=1800, le=2030, examples=[2003])
    LotArea: int = Field(gt=0, examples=[8450])
    BedroomAbvGr: int = Field(ge=0, le=20, examples=[3])
    Neighborhood: NeighborhoodName = Field(examples=["CollgCr"])


class PredictionResponse(BaseModel):
    predicted_price: float
    model_version: str
    request_id: str