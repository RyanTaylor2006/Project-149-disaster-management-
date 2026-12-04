from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import inspect, text

from app.database import Base, SessionLocal, engine
from app.routers import (
    allocations, analytics, disaster_reports, knowledge_base, notifications,
    operations, predictions, updates, volunteers, warehouses,
)
from app.services.operations_service import seed_warehouse_stock


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Create local SQLite tables and apply the small telemetry migration if needed.
    Base.metadata.create_all(bind=engine)
    columns = {column["name"] for column in inspect(engine).get_columns("vehicle_tracking")}
    additions = {
        "route_geometry": "JSON",
        "route_distance_km": "FLOAT DEFAULT 0 NOT NULL",
        "speed_kmph": "FLOAT DEFAULT 45 NOT NULL",
        "estimated_arrival_at": "TIMESTAMP",
    }
    with engine.begin() as connection:
        for name, definition in additions.items():
            if name not in columns:
                connection.execute(text(f"ALTER TABLE vehicle_tracking ADD COLUMN {name} {definition}"))

    db = SessionLocal()
    try:
        seed_warehouse_stock(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="Disaster Response Management API",
    description="Local college-project API with ML impact prediction and offline resource planning.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", "http://127.0.0.1:3000",
        "http://localhost:5173", "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions.router)
app.include_router(disaster_reports.router)
app.include_router(allocations.router)
app.include_router(warehouses.router)
app.include_router(operations.team_router)
app.include_router(operations.report_router)
app.include_router(operations.stock_router)
app.include_router(analytics.router)
app.include_router(knowledge_base.router)
app.include_router(volunteers.router)
app.include_router(notifications.router)
app.include_router(updates.router)


@app.get("/", tags=["Health"])
def root():
    return {"message": "Disaster Response Management API is running", "docs": "/docs"}


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok"}
