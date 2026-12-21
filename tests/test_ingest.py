import pandas as pd
from forecasting import ingest


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_fetch_demand_paginates(monkeypatch):
    """Con total=3 y length=2, debe hacer 2 requests y concatenar 3 filas."""
    pages = [
        {"response": {"total": "3", "data": [
            {"period": "2024-01-01T00", "respondent": "PJM", "type": "D", "value": "10"},
            {"period": "2024-01-01T01", "respondent": "PJM", "type": "D", "value": "11"},
        ]}},
        {"response": {"total": "3", "data": [
            {"period": "2024-01-01T02", "respondent": "PJM", "type": "D", "value": "12"},
        ]}},
    ]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params["offset"])
        return FakeResponse(pages[len(calls) - 1])

    monkeypatch.setattr(ingest.requests, "get", fake_get)

    df = ingest.fetch_demand(
        respondent="PJM",
        start="2024-01-01T00",
        end="2024-01-01T02",
        api_key="FAKE",
        page_length=2,
    )
    assert len(df) == 3
    assert calls == [0, 2]
    assert df.iloc[2]["value"] == 12.0


class FakeErrorResponse:
    """Respuesta HTTP fallida: raise_for_status lanza como lo haría requests."""

    def __init__(self, status_code):
        self.status_code = status_code

    def raise_for_status(self):
        raise ingest.requests.HTTPError(f"{self.status_code} error", response=self)


ONE_ROW_PAGE = {"response": {"total": "1", "data": [
    {"period": "2024-01-01T00", "respondent": "PJM", "type": "D", "value": "10"},
]}}


def _fetch_one():
    return ingest.fetch_demand(
        respondent="PJM", start="2024-01-01T00", end="2024-01-01T00", api_key="FAKE"
    )


def test_fetch_demand_reintenta_errores_transitorios(monkeypatch):
    """Un 503 y un timeout de la EIA (las fallas reales del cron) no tumban el run."""
    outcomes = [
        FakeErrorResponse(503),
        ingest.requests.ReadTimeout("read timed out"),
        FakeResponse(ONE_ROW_PAGE),
    ]
    sleeps = []

    def fake_get(url, params=None, timeout=None):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)

    df = _fetch_one()
    assert len(df) == 1
    assert outcomes == []  # se consumieron los 3 intentos
    assert sleeps == [5.0, 10.0]  # backoff exponencial entre intentos


def test_fetch_demand_no_reintenta_error_del_cliente(monkeypatch):
    """Un 403 (API key mala) no se arregla esperando: debe fallar al primer intento."""
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(1)
        return FakeErrorResponse(403)

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)

    try:
        _fetch_one()
        raise AssertionError("debía lanzar HTTPError")
    except ingest.requests.HTTPError:
        pass
    assert len(calls) == 1


def test_fetch_demand_se_rinde_tras_agotar_reintentos(monkeypatch):
    """Si la EIA sigue caída, el error original se propaga (el run debe fallar visible)."""
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(1)
        return FakeErrorResponse(503)

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)

    try:
        _fetch_one()
        raise AssertionError("debía lanzar HTTPError")
    except ingest.requests.HTTPError:
        pass
    assert len(calls) == ingest.MAX_ATTEMPTS


def test_parse_eia_response_shapes_dataframe(sample_eia_payload):
    df = ingest.parse_eia_response(sample_eia_payload)
    assert list(df.columns) == ["period", "respondent", "value"]
    assert len(df) == 2
    assert str(df["period"].dtype) == "datetime64[ns, UTC]"
    assert df["value"].dtype == "float64"
    assert df.iloc[0]["period"] == pd.Timestamp("2024-01-01T00:00", tz="UTC")
    assert df.iloc[0]["value"] == 85000.0


def test_parse_eia_response_empty(sample_eia_payload):
    empty = {"response": {"total": "0", "data": []}}
    df = ingest.parse_eia_response(empty)
    assert list(df.columns) == ["period", "respondent", "value"]
    assert len(df) == 0
    assert str(df["period"].dtype) == "datetime64[ns, UTC]"
