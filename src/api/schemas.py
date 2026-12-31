"""
Pydantic v2 Schemas for the Housing Price Prediction FastAPI Service.
"""

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class HouseFeaturesRequest(BaseModel):
    """Input payload representing market, neighborhood, and location features."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "date": "2022-06-30",
                "city_full": "Orlando-Kissimmee-Sanford",
                "zipcode": 32771,
                "median_list_price": 349999.0,
                "median_ppsf": 189.87,
                "median_list_ppsf": 195.53,
                "homes_sold": 282.0,
                "pending_sales": 250.0,
                "new_listings": 310.0,
                "inventory": 420.0,
                "median_dom": 24.0,
                "avg_sale_to_list": 1.01,
                "sold_above_list": 0.42,
                "off_market_in_two_weeks": 0.51,
                "school": 18.0,
                "park": 56.0,
                "Total_Population": 57074.0,
                "Median_Home_Value": 261800.0,
                "Per_Capita_Income": 33896.0,
                "Median_Rent": 1289.0,
            }
        },
    )

    # Core required fields
    date: str = Field(..., description="Observation date in YYYY-MM-DD format")
    city_full: str = Field(..., description="Metropolitan area name")
    zipcode: int = Field(..., ge=501, le=99950, description="5-digit US ZIP code")
    median_list_price: float = Field(..., gt=0, description="Median listing price ($)")

    # Market activity indicators (optional with None fallback for LightGBM)
    median_ppsf: Optional[float] = Field(default=None, ge=0)
    median_list_ppsf: Optional[float] = Field(default=None, ge=0)
    homes_sold: Optional[float] = Field(default=None, ge=0)
    pending_sales: Optional[float] = Field(default=None, ge=0)
    new_listings: Optional[float] = Field(default=None, ge=0)
    inventory: Optional[float] = Field(default=None, ge=0)
    median_dom: Optional[float] = Field(default=None, ge=0)
    avg_sale_to_list: Optional[float] = Field(default=None, ge=0)
    sold_above_list: Optional[float] = Field(default=None, ge=0, le=1)
    off_market_in_two_weeks: Optional[float] = Field(default=None, ge=0, le=1)

    # Nearby amenities
    bank: Optional[float] = Field(default=None, ge=0)
    bus: Optional[float] = Field(default=None, ge=0)
    hospital: Optional[float] = Field(default=None, ge=0)
    mall: Optional[float] = Field(default=None, ge=0)
    park: Optional[float] = Field(default=None, ge=0)
    restaurant: Optional[float] = Field(default=None, ge=0)
    school: Optional[float] = Field(default=None, ge=0)
    station: Optional[float] = Field(default=None, ge=0)
    supermarket: Optional[float] = Field(default=None, ge=0)

    # Census demographics (LightGBM handles NaN natively if omitted)
    Total_Population: Optional[float] = Field(default=None, ge=0)
    Median_Age: Optional[float] = Field(default=None, ge=0)
    Per_Capita_Income: Optional[float] = Field(default=None, ge=0)
    Total_Families_Below_Poverty: Optional[float] = Field(default=None, ge=0)
    Total_Housing_Units: Optional[float] = Field(default=None, ge=0)
    Median_Rent: Optional[float] = Field(default=None, ge=0)
    Median_Home_Value: Optional[float] = Field(default=None, ge=0)
    Total_Labor_Force: Optional[float] = Field(default=None, ge=0)
    Unemployed_Population: Optional[float] = Field(default=None, ge=0)
    Total_School_Age_Population: Optional[float] = Field(default=None, ge=0)
    Total_School_Enrollment: Optional[float] = Field(default=None, ge=0)
    Median_Commute_Time: Optional[float] = Field(default=None, ge=0)


class PredictionResponse(BaseModel):
    """Response schema for /predict endpoint."""

    predicted_price: float
    city_full: str
    zipcode: int


class ShapDriver(BaseModel):
    """Single SHAP feature contribution."""

    feature: str
    value: Optional[float]
    shap_impact: float


class ExplainResponse(BaseModel):
    """Response schema for /explain endpoint (Price + SHAP + GenAI Advice)."""

    predicted_price: float
    base_value: float
    top_positive_drivers: list[ShapDriver]
    top_negative_drivers: list[ShapDriver]
    ai_advice: str


class HealthResponse(BaseModel):
    """Response schema for /health endpoint."""

    status: str
    model_loaded: bool