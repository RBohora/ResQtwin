
from app.services import routing_service


def test_both_routes_found(monkeypatch):
    def mock_calculate(origin, destination, model):
        return {"status": "ROUTE_FOUND", "model": model}

    monkeypatch.setattr(
        routing_service, "_calculate_route", mock_calculate
    )

    result = routing_service.compare_routes(None, None)

    assert result["status"] == "SUCCESS"
    assert result["osm_route"]["status"] == "ROUTE_FOUND"
    assert result["flood_aware_route"]["status"] == "ROUTE_FOUND"


def test_only_osm_route_found(monkeypatch):
    def mock_calculate(origin, destination, model):
        if model == "osm":
            return {"status": "ROUTE_FOUND", "model": model}
        return {"status": "ROUTE_UNAVAILABLE", "model": model}

    monkeypatch.setattr(
        routing_service, "_calculate_route", mock_calculate
    )

    result = routing_service.compare_routes(None, None)

    assert result["status"] == "PARTIAL_SUCCESS"


def test_only_flood_route_found(monkeypatch):
    def mock_calculate(origin, destination, model):
        if model == "ai_flood":
            return {"status": "ROUTE_FOUND", "model": model}
        return {"status": "ROUTE_UNAVAILABLE", "model": model}

    monkeypatch.setattr(
        routing_service, "_calculate_route", mock_calculate
    )

    result = routing_service.compare_routes(None, None)

    assert result["status"] == "PARTIAL_SUCCESS"


def test_neither_route_found(monkeypatch):
    def mock_calculate(origin, destination, model):
        return {"status": "ROUTE_UNAVAILABLE", "model": model}

    monkeypatch.setattr(
        routing_service, "_calculate_route", mock_calculate
    )

    result = routing_service.compare_routes(None, None)

    assert result["status"] == "NO_ROUTE_FOUND"
