"""Offline route estimates based on straight-line geographic distance."""

from datetime import datetime, timedelta, timezone

from app.services import allocation_service


def route_between(
    origin_latitude: float, origin_longitude: float,
    destination_latitude: float, destination_longitude: float,
    road_risks: list[dict] | None = None,
) -> dict:
    """Estimate distance and ETA locally; this is not road-network navigation."""
    direct_km = allocation_service.haversine_distance_km(
        origin_latitude, origin_longitude, destination_latitude, destination_longitude
    )
    geometry = {
        "type": "LineString",
        "coordinates": [[origin_longitude, origin_latitude], [destination_longitude, destination_latitude]],
    }
    duration_minutes = direct_km / 40.0 * 60.0
    risks_present = bool(road_risks)
    return {
        "distance_km": round(direct_km, 2),
        "duration_minutes": round(duration_minutes, 1),
        "geometry": geometry,
        "route_source": "straight_line_estimate",
        "excluded_road_risk_ids": [],
        "route_safety_status": "manual_review_required" if risks_present else "offline_estimate",
    }



def plan_route(latitude: float, longitude: float, road_risks: list[dict] | None = None) -> dict:
    """Estimate a straight-line journey from the nearest listed warehouse."""
    inventory = allocation_service.load_inventory()
    warehouses = inventory[["WarehouseID", "WarehouseName", "State", "Latitude", "Longitude"]].drop_duplicates("WarehouseID")
    warehouses["distance_to_disaster_km"] = warehouses.apply(
        lambda row: allocation_service.haversine_distance_km(
            latitude, longitude, float(row.Latitude), float(row.Longitude)
        ), axis=1
    )
    warehouse = warehouses.sort_values("distance_to_disaster_km").iloc[0]
    route = route_between(float(warehouse.Latitude), float(warehouse.Longitude), latitude, longitude, road_risks)
    eta = datetime.now(timezone.utc) + timedelta(minutes=route["duration_minutes"])
    return {
        "warehouse_id": warehouse.WarehouseID,
        "warehouse_name": warehouse.WarehouseName,
        "warehouse_state": warehouse.State,
        "distance_km": route["distance_km"],
        "duration_minutes": route["duration_minutes"],
        "estimated_arrival_at": eta,
        "route_source": route["route_source"],
        "geometry": route["geometry"],
        "excluded_road_risk_ids": route["excluded_road_risk_ids"],
        "route_safety_status": route["route_safety_status"],
    }
