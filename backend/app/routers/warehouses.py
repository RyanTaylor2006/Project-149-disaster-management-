from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models import User, WarehouseStock
from app.schemas import WarehouseResponse

router = APIRouter(prefix="/api/v1/warehouses", tags=["Warehouses"])


@router.get("", response_model=list[WarehouseResponse])
def list_warehouses(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """List warehouses and the current local inventory."""
    stocks = list(db.scalars(select(WarehouseStock).order_by(WarehouseStock.warehouse_id, WarehouseStock.resource)))
    warehouses: dict[str, dict] = {}
    for stock in stocks:
        warehouse = warehouses.setdefault(stock.warehouse_id, {
            "warehouse_id": stock.warehouse_id,
            "warehouse_name": stock.warehouse_name,
            "state": stock.state,
            "latitude": stock.latitude,
            "longitude": stock.longitude,
            "inventory": [],
        })
        warehouse["inventory"].append({"resource": stock.resource, "available_quantity": stock.available_quantity})
    return list(warehouses.values())
