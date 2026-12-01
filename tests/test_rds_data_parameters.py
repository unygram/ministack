"""Data API binding regressions against a disposable PostgreSQL database."""

import json

import pytest

from ministack.services import rds_data

DATABASE = {"resourceArn": "bindings-test", "secretArn": "synthetic-secret", "database": "test"}


def execute(sql, parameters):
    status, _, body = rds_data._execute_statement({**DATABASE, "sql": sql, "parameters": parameters})
    return status, json.loads(body)


@pytest.mark.data_plane
def test_time_hint_requires_seconds_for_single_and_batch_statements(rds_data_postgres):
    with rds_data_postgres.cursor() as cursor:
        cursor.execute("CREATE TABLE opening_hours (opens_at time)")
    sql = "INSERT INTO opening_hours VALUES (:t)"

    def hinted(value):
        return [{"name": "t", "value": {"stringValue": value}, "typeHint": "TIME"}]

    status, error = execute(sql, hinted("08:00"))
    assert status == 400
    assert error["__type"] == "DatabaseErrorException"
    assert error["message"] == "Parse Error for Time: premature end of input"

    status, _, body = rds_data._batch_execute_statement({
        **DATABASE, "sql": sql, "parameterSets": [hinted("08:00:00"), hinted("17:00")],
    })
    assert status == 400
    assert json.loads(body)["__type"] == "DatabaseErrorException"
    with rds_data_postgres.cursor() as cursor:
        cursor.execute("SELECT count(*) FROM opening_hours")
        assert cursor.fetchone() == (0,)

    status, result = execute(sql, hinted("08:00:00"))
    assert status == 200, result
    status, _, body = rds_data._batch_execute_statement({
        **DATABASE, "sql": sql, "parameterSets": [hinted("17:00:00.123")],
    })
    assert status == 200, body
    status, result = execute("SELECT :t", [{"name": "t", "value": {"stringValue": "08:00"}}])
    assert status == 200
    assert result["records"] == [[{"stringValue": "08:00"}]]
    with rds_data_postgres.cursor() as cursor:
        cursor.execute("SELECT opens_at::text FROM opening_hours ORDER BY opens_at")
        assert cursor.fetchall() == [("08:00:00",), ("17:00:00.123",)]


@pytest.mark.data_plane
def test_time_validation_allows_omitted_bindings_and_typed_null(rds_data_postgres):
    status, result = execute("SELECT 1", None)
    assert status == 200, result
    status, result = execute("SELECT :t::time", [{"name": "t", "typeHint": "TIME", "value": {"isNull": True}}])
    assert status == 200, result
    assert result["records"] == [[{"isNull": True}]]
    status, _, body = rds_data._batch_execute_statement({**DATABASE, "sql": "SELECT 1", "parameterSets": None})
    assert status == 200, body


@pytest.mark.data_plane
def test_postgres_function_resolution_uses_data_api_types(rds_data_postgres):
    with rds_data_postgres.cursor() as cursor:
        cursor.execute(
            "CREATE FUNCTION read_counter(text, bigint, timestamptz) RETURNS bigint "
            "LANGUAGE sql AS 'SELECT $2'"
        )
    parameters = [
        {"name": "key", "value": {"stringValue": "synthetic"}},
        {"name": "window", "value": {"longValue": 1}},
        {"name": "at", "value": {"stringValue": "2026-01-01 00:00:00"}},
    ]
    sql = "SELECT read_counter(:key, :window, :at)"
    status, error = execute(sql, parameters)
    assert status == 400
    assert "function read_counter(text, bigint, text) does not exist" in error["message"]

    status, result = execute("SELECT read_counter(:key, :window, :at::timestamptz)", parameters)
    assert status == 200, result
    assert result["records"] == [[{"longValue": 1}]]

    parameters[-1]["typeHint"] = "TIMESTAMP"
    status, result = execute(sql, parameters)
    assert status == 200, result
    assert result["records"] == [[{"longValue": 1}]]


@pytest.mark.data_plane
def test_postgres_batch_binds_each_parameter_set_independently(rds_data_postgres):
    with rds_data_postgres.cursor() as cursor:
        cursor.execute("CREATE TABLE observed_types (id serial, kind text)")
    values = [
        ({"longValue": 1}, None, "bigint"),
        ({"stringValue": "1"}, None, "text"),
        ({"doubleValue": 1.25}, None, "double precision"),
        ({"booleanValue": True}, None, "boolean"),
        ({"blobValue": "AQ=="}, None, "bytea"),
        ({"stringValue": "2026-01-01"}, "DATE", "date"),
        ({"stringValue": "1.23"}, "DECIMAL", "numeric"),
        ({"stringValue": "{}"}, "JSON", "json"),
        ({"stringValue": "12:00:00"}, "TIME", "time without time zone"),
        ({"stringValue": "2026-01-01 00:00:00"}, "TIMESTAMP", "timestamp without time zone"),
        ({"stringValue": "00000000-0000-0000-0000-000000000001"}, "UUID", "uuid"),
    ]
    sets = [[{"name": "v", "value": value, **({"typeHint": hint} if hint else {})}]
            for value, hint, _ in values]
    status, _, body = rds_data._batch_execute_statement({
        **DATABASE, "sql": "INSERT INTO observed_types (kind) VALUES (pg_typeof(:v)::text)",
        "parameterSets": sets,
    })
    assert status == 200, body
    with rds_data_postgres.cursor() as cursor:
        cursor.execute("SELECT kind FROM observed_types ORDER BY id")
        assert [row[0] for row in cursor.fetchall()] == [kind for _, _, kind in values]
