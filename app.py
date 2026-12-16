from contextlib import asynccontextmanager

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = "model.joblib"

FEATURE_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    # Load model once when API starts
    model = joblib.load(MODEL_PATH)

    yield


app = FastAPI(lifespan=lifespan)


class MachineInput(BaseModel):
    unit_id: str | None = None
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: MachineInput):

    input_data = pd.DataFrame(
        [[
            data.air_temp_k,
            data.process_temp_k,
            data.rotational_speed_rpm,
            data.torque_nm,
            data.tool_wear_min
        ]],
        columns=FEATURE_COLUMNS
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    failure_index = list(model.classes_).index(1)

    probability_failure = float(probabilities[failure_index])

    return {
        "unit_id": data.unit_id,
        "prediction": prediction,
        "probability_of_failure": round(probability_failure, 4)
    }
