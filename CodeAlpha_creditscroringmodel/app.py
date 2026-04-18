from fastapi import FastAPI, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from fastapi.responses import HTMLResponse
import joblib
import numpy as np
import uvicorn
from typing import List
from pydantic import BaseModel

app = FastAPI(title="Credit Scoring App")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

MODEL_PATH = "models/credit_model.pkl"

class CreditFeatures(BaseModel):
    age: float
    income: float
    debt_ratio: float
    months_loan: float
    late_payments: float
    credit_util: float
    num_credit_lines: float
    recent_inquiries: float

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(features: CreditFeatures):
    try:
        model = joblib.load(MODEL_PATH)
        feature_array = np.array([[features.age, features.income, features.debt_ratio, 
                                 features.months_loan, features.late_payments, 
                                 features.credit_util, features.num_credit_lines, 
                                 features.recent_inquiries]])
        feature_array_scaled = model['scaler'].transform(feature_array)
        
        lr_pred = model['models']['lr'].predict_proba(feature_array_scaled)[0, 1]
        dt_pred = model['models']['dt'].predict_proba(feature_array_scaled)[0, 1]
        rf_pred = model['models']['rf'].predict_proba(feature_array_scaled)[0, 1]
        
        ensemble_prob = (lr_pred + dt_pred + rf_pred) / 3
        
        risk_level = "Low Risk" if ensemble_prob < 0.3 else "Medium Risk" if ensemble_prob < 0.7 else "High Risk"
        
        return {
            "good_credit_prob": float(ensemble_prob),
            "risk_level": risk_level,
            "model_votes": {
                "Logistic": round(lr_pred, 3),
                "Decision Tree": round(dt_pred, 3),
                "Random Forest": round(rf_pred, 3)
            },
            "features_used": model['feature_names']
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

