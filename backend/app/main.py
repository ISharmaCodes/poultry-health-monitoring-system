from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.prediction import router as prediction_router
from app.database.database import initialize_database


app = FastAPI(
    title="Poultry Health Monitoring System",
    description="Edge-based AI poultry health monitoring system",
    version="1.0.0"
)

initialize_database()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(prediction_router)


@app.get("/")
def root():
    return {
        "message": "Poultry Health Monitoring System is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }