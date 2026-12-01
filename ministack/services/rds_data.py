# Copyright (c) 2026 MiniStack Contributors. SPDX-License-Identifier: MIT
# Copies or substantial portions, including AI-assisted ports or rewrites, must retain this notice (see LICENSE).
"""
RDS Data API Service Emulator.
REST-style JSON API (POST /Execute, /BeginTransaction, etc.)
Routes SQL to real database containers managed by the RDS service emulator.
"""

import json
import logging
import re
import threading
import uuid

from ministack.core.arn import ArnParseError, parse_arn
from ministack.core.concurrency import run_reentrant
from ministack.core.responses import AccountRegionScopedDict, error_response_json, get_account_id, json_response

logger = logging.getLogger("rds-data")

# Active transactions: txn_id -> {conn, engine, resourceArn, database, busy?, discard?}
_transactions: dict = {}
_lock = threading.Lock()
_generation = 0

# In-memory tracking for stub mode: remember databases/users created via SQL.
# Keyed by cluster identifier.
_stub_databases = AccountRegionScopedDict()   # cluster_id -> set of database names
_stub_users = AccountRegionScopedDict()       # cluster_id -> set of usernames
_stub_grants = AccountRegionScopedDict()      # cluster_id -> {username -> list of grant strings}


def _error(code, message, status=400):
    return error_response_json(code, message, status)


def _transient_database_error(message):
    return _error("DatabaseUnavailableException", message, 504)


def _has_real_endpoint(instance):
    """Return true when RDS assigned an endpoint backed by a real container."""
    endpoint = instance.get("Endpoint", {})
    return (
        isinstance(endpoint, dict)
        and bool(endpoint.get("Port"))
        and bool(instance.get("_docker_container_id"))
    )


def _is_connection_error(exc):
    err_str = str(exc)
    return any(
        marker in err_str
        for marker in (
            "Can't connect",
            "Connection refused",
            "Connection reset",
            "timed out",
            "Name or service not known",
            "Temporary failure in name resolution",
        )
    )


def _stub_success():
    """Return a minimal successful ExecuteStatement response for mock environments."""
    return json_response({
        "numberOfRecordsUpdated": 0,
        "generatedFields": [],
        "records": [],
    })


def _stub_unsupported_sql_error(sql):
    return _error(
        "BadRequestException",
        f"Unsupported SQL in RDS Data API stub mode: {sql}",
    )


def _cluster_id_from_arn(resource_arn):
    """Return a stable, region-qualified key for per-cluster stub state."""
    try:
        spec = parse_arn(resource_arn)
    except ArnParseError:
        return resource_arn
    if spec.service == "rds":
        return f"{spec.account_id}:{spec.region}:{spec.resource}"
    return resource_arn


_CREATE_DB_RE = re.compile(
    r"CREATE\s+DATABASE\s+(?:IF\s+NOT\s+EXISTS\s+)?`?(\w+)`?", re.IGNORECASE)
_CREATE_USER_RE = re.compile(
    r"CREATE\s+USER\s+(?:IF\s+NOT\s+EXISTS\s+)?'([^']+)'", re.IGNORECASE)
_DROP_USER_RE = re.compile(
    r"DROP\s+USER\s+(?:IF\s+EXISTS\s+)?'([^']+)'", re.IGNORECASE)
_DROP_DB_RE = re.compile(
    r"DROP\s+DATABASE\s+(?:IF\s+EXISTS\s+)?`?(\w+)`?", re.IGNORECASE)
_GRANT_RE = re.compile(
    r"(GRANT\s+.+?\s+TO\s+'([^']+)'.*)", re.IGNORECASE | re.DOTALL)
_REVOKE_RE = re.compile(
    r"REVOKE\s+.+?\s+FROM\s+'([^']+)'", re.IGNORECASE | re.DOTALL)
_SHOW_DATABASES_RE = re.compile(
    r"SHOW\s+DATABASES", re.IGNORECASE)
_SELECT_SCHEMATA_RE = re.compile(
    r"SELECT\s+schema_name\s+FROM\s+information_schema\.schemata", re.IGNORECASE)
_SELECT_USER_RE = re.compile(
    r"SELECT\s+.*FROM\s+mysql\.user\s+WHERE\s+User\s*=\s*'([^']+)'", re.IGNORECASE)
_SHOW_GRANTS_RE = re.compile(
    r"SHOW\s+GRANTS\s+FOR\s+'([^']+)'", re.IGNORECASE)


def _stub_execute(resource_arn, sql):
    """Handle SQL in stub mode: track creates, respond to queries."""
    cid = _cluster_id_from_arn(resource_arn)

    # Track CREATE DATABASE
    m = _CREATE_DB_RE.search(sql)
    if m:
        _stub_databases.setdefault(cid, set()).add(m.group(1))
        logger.info("Stub: tracked CREATE DATABASE %s on %s", m.group(1), cid)
        return _stub_success()

    # Track CREATE USER
    m = _CREATE_USER_RE.search(sql)
    if m:
        _stub_users.setdefault(cid, set()).add(m.group(1))
        logger.info("Stub: tracked CREATE USER %s on %s", m.group(1), cid)
        return _stub_success()

    # Track DROP USER
    m = _DROP_USER_RE.search(sql)
    if m:
        _stub_users.get(cid, set()).discard(m.group(1))
        _stub_grants.get(cid, {}).pop(m.group(1), None)
        logger.info("Stub: tracked DROP USER %s on %s", m.group(1), cid)
        return _stub_success()

    # Track DROP DATABASE
    m = _DROP_DB_RE.search(sql)
    if m:
        _stub_databases.get(cid, set()).discard(m.group(1))
        logger.info("Stub: tracked DROP DATABASE %s on %s", m.group(1), cid)
        return _stub_success()

    # Track GRANT
    m = _GRANT_RE.search(sql)
    if m:
        grant_str, username = m.group(1).strip(), m.group(2)
        _stub_grants.setdefault(cid, {}).setdefault(username, []).append(grant_str)
        logger.info("Stub: tracked GRANT for %s on %s", username, cid)
        return _stub_success()

    # Track REVOKE
    m = _REVOKE_RE.search(sql)
    if m:
        username = m.group(1)
        _stub_grants.get(cid, {}).pop(username, None)
        logger.info("Stub: tracked REVOKE for %s on %s", username, cid)
        return _stub_success()

    # Respond to SHOW DATABASES
    if _SHOW_DATABASES_RE.search(sql):
        dbs = _stub_databases.get(cid, set())
        # Always include system databases
        all_dbs = {"information_schema", "mysql", "performance_schema", "sys"} | dbs
        records = [[{"stringValue": db}] for db in sorted(all_dbs)]
        return json_response({
            "numberOfRecordsUpdated": 0,
            "generatedFields": [],
            "records": records,
        })

    # Respond to SELECT schema_name FROM information_schema.schemata ...
    if _SELECT_SCHEMATA_RE.search(sql):
        dbs = _stub_databases.get(cid, set())
        all_dbs = {"information_schema", "mysql", "performance_schema", "sys"} | dbs
        # Filter by WHERE clause if present
        in_match = re.search(r"WHERE\s+schema_name\s+IN\s*\(([^)]+)\)", sql, re.IGNORECASE)
        eq_match = re.search(r"WHERE\s+schema_name\s*=\s*'([^']+)'", sql, re.IGNORECASE)
        if in_match:
            requested = {s.strip().strip("'\"") for s in in_match.group(1).split(",")}
            matching = all_dbs & requested
        elif eq_match:
            name = eq_match.group(1)
            matching = {name} if name in all_dbs else set()
        else:
            matching = all_dbs
        records = [[{"stringValue": db}] for db in sorted(matching)]
        return json_response({
            "numberOfRecordsUpdated": 0,
            "generatedFields": [],
            "records": records,
        })

    # Respond to SELECT ... FROM mysql.user WHERE User = '...'
    m = _SELECT_USER_RE.search(sql)
    if m:
        username = m.group(1)
        users = _stub_users.get(cid, set())
        if username in users:
            # Check if it's asking for a specific column (privilege check)
            col_match = re.match(r"SELECT\s+(\w+)\s+FROM", sql, re.IGNORECASE)
            if col_match and col_match.group(1).lower() != "user":
                # Privilege column query — return "Y" for any privilege
                return json_response({
                    "numberOfRecordsUpdated": 0,
                    "generatedFields": [],
                    "records": [[{"stringValue": "Y"}]],
                })
            return json_response({
                "numberOfRecordsUpdated": 0,
                "generatedFields": [],
                "records": [[{"stringValue": username}]],
            })
        return _stub_success()

    # Respond to SHOW GRANTS FOR '...'
    m = _SHOW_GRANTS_RE.search(sql)
    if m:
        username = m.group(1)
        grants = _stub_grants.get(cid, {}).get(username, [])
        records = [[{"stringValue": g}] for g in grants]
        return json_response({
            "numberOfRecordsUpdated": 0,
            "generatedFields": [],
            "records": records,
        })

    return _stub_unsupported_sql_error(sql)


def _resolve_target(resource_arn):
    """Find RDS cluster metadata and a SQL target from a resourceArn.

    Standalone DB instance ARNs remain a deliberate local-development
    divergence from AWS's cluster-only Data API; they have no cluster
    metadata to return or endpoint setting to enforce.
    """
    from ministack.services import rds

    parsed = rds._parse_rds_arn(resource_arn)
    if not parsed:
        return None, None, None

    spec, resource_type, resource_id = parsed
    if resource_type == "db":
        if spec.account_id != get_account_id():
            return None, None, None
        instance = rds._instances.get_scoped(spec.account_id, spec.region, resource_id)
        if instance:
            cluster = None
            cluster_id = instance.get("DBClusterIdentifier")
            if cluster_id:
                cluster = rds._clusters.get_scoped(
                    spec.account_id,
                    spec.region,
                    cluster_id,
                )
            return instance, instance.get("Engine", "postgres"), cluster
        return None, None, None

    if resource_type != "cluster":
        return None, None, None

    cluster = rds._resolve_cluster(resource_arn)
    if not cluster:
        return None, None, None

    engine = cluster.get("Engine", "postgres")
    cluster_id = cluster["DBClusterIdentifier"]

    # Aurora Serverless has no customer-managed DB instances and retains its
    # intentional in-memory Data API stub. Provisioned clusters, however, must
    # have an available member before SQL can run.
    if cluster.get("EngineMode") == "serverless":
        return cluster, engine, cluster

    member_ids = {
        member.get("DBInstanceIdentifier")
        for member in cluster.get("DBClusterMembers", [])
        if member.get("DBInstanceIdentifier")
    }
    if not member_ids or not cluster.get("_shared_container_ready", True):
        return None, engine, cluster

    # Find an instance belonging to this cluster
    for inst in rds._instances.values_scoped(spec.account_id, spec.region):
        if (
            inst.get("DBClusterIdentifier") == cluster_id
            and inst.get("DBInstanceIdentifier") in member_ids
            and inst.get("DBInstanceStatus") == "available"
        ):
            # Aurora members intentionally share one backing container. During
            # creation, recover its endpoint from the cluster if this member's
            # control-plane record has not been stamped yet.
            if not inst.get("Endpoint") and cluster.get("_shared_endpoint"):
                inst["Endpoint"] = dict(cluster["_shared_endpoint"])
                inst["_docker_container_id"] = cluster.get("_shared_container_id")
                inst["_internal_address"] = cluster.get("_shared_internal_address")
                inst["_internal_port"] = cluster.get("_shared_internal_port")
            return inst, engine, cluster

    # The cluster exists, but it has no available compute to accept SQL.
    return None, engine, cluster


def _resolve_cluster(resource_arn):
    """Find RDS cluster and a member instance from a resourceArn."""
    instance, engine, _cluster = _resolve_target(resource_arn)
    return instance, engine


def _cluster_resolution_error(resource_arn, engine):
    if engine:
        return _transient_database_error(
            f"Database cluster has no available DB instances: {resource_arn}",
        )
    return _error(
        "BadRequestException",
        f"Database cluster not found for ARN: {resource_arn}",
    )


def _http_endpoint_not_enabled_error(resource_arn):
    return _error(
        "HttpEndpointNotEnabledException",
        f"HTTP endpoint is not enabled for cluster ARN: {resource_arn}",
    )


def _transaction_not_found_error(txn_id):
    return _error(
        "TransactionNotFoundException",
        f"Transaction {txn_id} not found",
        404,
    )


def _transaction_completion_not_found_error(txn_id):
    return _error(
        "NotFoundException",
        f"Transaction {txn_id} not found",
        404,
    )


def _claim_transaction(txn_id, resource_arn, *, completing=False):
    """Lease one connection without waiting on SQL or another request's lease."""
    with _lock:
        txn = _transactions.get(txn_id)
        if not txn or txn.get("resourceArn") != resource_arn:
            error = _transaction_completion_not_found_error if completing else _transaction_not_found_error
            return None, error(txn_id)
        if txn.get("busy"):
            # Documented Aurora PostgreSQL Data API behavior; do not queue work
            # on a connection that may be executing, committing or rolling back.
            return None, _error("DatabaseErrorException", "Transaction is still running a query")
        txn["busy"] = True
        return txn, None


def _close_connection(conn):
    try:
        conn.close()
    except Exception:
        logger.warning("Failed to close an RDS Data API connection")


def _release_transaction(txn_id, txn, *, completed=False):
    with _lock:
        txn["busy"] = False
        if completed and _transactions.get(txn_id) is txn:
            _transactions.pop(txn_id)
        close = completed or txn.get("discard", False)
    # reset() may retire an in-flight transaction, but must not close its
    # connection until the driver call has actually finished.
    if close:
        _close_connection(txn["conn"])


def _validate_http_endpoint_enabled(cluster, resource_arn):
    if cluster is not None and not cluster.get("HttpEndpointEnabled", False):
        return _http_endpoint_not_enabled_error(resource_arn)
    return None


def _is_statement_timeout_error(exc):
    err_str = str(exc).lower()
    return any(
        marker in err_str
        for marker in (
            "statement timeout",
            "statement timed out",
            "max_statement_time",
            "maximum statement execution time",
        )
    )


def _sql_execution_error(exc):
    if _is_statement_timeout_error(exc):
        return _error("StatementTimeoutException", f"Statement timed out: {exc}", 400)
    if _is_connection_error(exc):
        logger.warning("DB connection failed for real endpoint: %s", exc)
        return _transient_database_error(f"Database endpoint is not available: {exc}")
    return _error("BadRequestException", f"Database error: {exc}")


def _get_secret_credentials(secret_arn):
    """Extract username and password from a Secrets Manager secret.

    Returns (username, password) where username may be None if the secret
    doesn't contain one.
    """
    from ministack.services import secretsmanager

    _name, secret = secretsmanager._resolve(secret_arn, use_arn_scope=True)
    if not secret:
        return None, None
    return _credentials_from_secret(secret)


def _require_secret_credentials(secret_arn):
    from ministack.services import secretsmanager

    _name, secret = secretsmanager._resolve(secret_arn, use_arn_scope=True)
    if not secret:
        return None, None, _error(
            "SecretsErrorException",
            f"Secret not found for ARN: {secret_arn}",
        )
    if secret.get("DeletedDate"):
        return None, None, _error(
            "SecretsErrorException",
            f"Secret is scheduled for deletion for ARN: {secret_arn}",
        )
    user, password = _credentials_from_secret(secret)
    if not password:
        return None, None, _error(
            "InvalidSecretException",
            f"Secret does not contain a password for ARN: {secret_arn}",
        )
    return user, password, None


def _credentials_from_secret_string(secret_string):
    try:
        parsed = json.loads(secret_string)
    except (json.JSONDecodeError, TypeError):
        return None, secret_string
    if isinstance(parsed, dict):
        return parsed.get("username"), parsed.get("password")
    return None, secret_string


def _credentials_from_secret(secret):
    # Find the AWSCURRENT version
    for _vid, ver in secret.get("Versions", {}).items():
        if "AWSCURRENT" in ver.get("Stages", []):
            secret_string = ver.get("SecretString")
            if secret_string:
                return _credentials_from_secret_string(secret_string)
    # Fallback to any version
    for _vid, ver in secret.get("Versions", {}).items():
        secret_string = ver.get("SecretString")
        if secret_string:
            return _credentials_from_secret_string(secret_string)
    return None, None


def _connect(instance, engine, database=None, password=None,
             username=None):
    """Create a database connection to the real container."""
    # Prefer the internal (Docker-network) address when available so the
    # Data API can reach sibling containers.  Fall back to the public
    # endpoint for host-mode or non-Docker setups.
    host = (instance.get("_internal_address")
            or instance.get("Endpoint", {}).get("Address", "localhost"))
    port = (instance.get("_internal_port")
            or instance.get("Endpoint", {}).get("Port", 5432))
    db = database or ""
    pw = "password" if password is None else password

    if "mysql" in engine or "aurora-mysql" in engine or "mariadb" in engine:
        try:
            import pymysql
        except ImportError:
            raise ImportError(
                "pymysql is required for MySQL/Aurora MySQL rds-data support. "
                "Install with: pip install pymysql"
            )
        # In Docker MySQL, 'root' has full privileges. Map the master
        # user (or absent username) to root. Non-master usernames pass
        # through for user-level operations.
        master = instance.get("MasterUsername", "admin")
        if not username or username == master:
            connect_user = "root"
        else:
            connect_user = username
        return pymysql.connect(
            host=host, port=int(port), user=connect_user,
            password=pw, database=db or None, autocommit=True,
        )
    else:
        try:
            import psycopg2
            import psycopg2.extras
        except ImportError:
            raise ImportError(
                "psycopg2 is required for PostgreSQL/Aurora PostgreSQL rds-data support. "
                "Install with: pip install psycopg2-binary"
            )
        pg_user = username or instance.get("MasterUsername", "admin")
        conn = psycopg2.connect(
            host=host, port=int(port), user=pg_user,
            password=pw, dbname=db or "postgres",
        )
        # Parity with the pymysql branch: a non-transactional ExecuteStatement
        # must commit, otherwise psycopg2's implicit transaction is rolled back
        # when the connection closes and the write is lost.
        conn.autocommit = True
        # Aurora Data API returns json/jsonb as its stored JSON *text*. Stop
        # psycopg2 from auto-parsing it into a dict/list (which _field_value
        # would then emit as an invalid single-quoted Python repr). Scoped to
        # this connection so other psycopg2 users are unaffected.
        psycopg2.extras.register_default_json(conn_or_curs=conn, loads=lambda x: x)
        psycopg2.extras.register_default_jsonb(conn_or_curs=conn, loads=lambda x: x)
        return conn


def _generated_fields(cursor, engine):
    """The AUTO_INCREMENT value MySQL assigned; Aurora PostgreSQL returns none (use RETURNING)."""
    if engine in ("postgres", "aurora-postgresql") or not cursor.lastrowid:
        return []
    return [{"longValue": cursor.lastrowid}]


def _field_value(val, type_name=None):
    """Convert a Python value to an RDS Data API Field object."""
    if val is None:
        return {"isNull": True}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"longValue": val}
    if isinstance(val, float):
        return {"doubleValue": val}
    # psycopg2 returns PostgreSQL bytea as memoryview, not bytes.
    if isinstance(val, (bytes, bytearray, memoryview)):
        import base64
        return {"blobValue": base64.b64encode(val).decode()}
    return {"stringValue": str(val)}


def _column_metadata(description, engine):
    """Convert DB-API cursor.description to RDS Data API columnMetadata."""
    if not description:
        return []
    metadata = []
    for col in description:
        name = col[0]
        type_code = col[1]
        metadata.append({
            "arrayBaseColumnType": 0,
            "isAutoIncrement": False,
            "isCaseSensitive": True,
            "isCurrency": False,
            "isSigned": True,
            "label": name,
            "name": name,
            "nullable": 1,
            "precision": col[4] if col[4] else 0,
            "scale": col[5] if col[5] else 0,
            "schemaName": "",
            "tableName": "",
            "type": type_code if isinstance(type_code, int) else 12,
            "typeName": "VARCHAR",
        })
    return metadata


# A :name placeholder: a colon (not part of a "::" cast) followed by a word
# token. Greedy \w+ consumes the whole name in one match, so ":1" and ":10"
# are distinct tokens rather than one being a substring shadow of the other.
_RE_NAMED_PARAM = re.compile(r"(?<!:):(\w+)")
_TIME_PARAMETER = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]{1,3})?")


def _validate_time_parameters(parameter_sets):
    # PostgreSQL accepts HH:MM but the Data API parses hinted times before executing SQL.
    if parameter_sets is not None and not isinstance(parameter_sets, list):
        return _error("BadRequestException", "Invalid SQL parameter sets")
    for parameters in parameter_sets or []:
        if parameters is not None and not isinstance(parameters, list):
            return _error("BadRequestException", "Invalid SQL parameters")
        for param in parameters or []:
            if not isinstance(param, dict) or not isinstance(param.get("value"), dict):
                return _error("BadRequestException", "Invalid SQL parameter")
            value = param["value"].get("stringValue")
            if param.get("typeHint") == "TIME" and isinstance(value, str) and not _TIME_PARAMETER.fullmatch(value):
                reason = "premature end of input" if re.fullmatch(r"[0-9]{2}:[0-9]{2}", value) else "invalid time"
                return _error("DatabaseErrorException", f"Parse Error for Time: {reason}")


_POSTGRES_HINT_TYPES = {
    "DATE": "date", "DECIMAL": "numeric", "JSON": "json",
    "TIME": "time", "TIMESTAMP": "timestamp", "UUID": "uuid",
}


def _postgres_parameter_type(param):
    # psycopg2 renders strings and numbers as literals, which PostgreSQL would
    # otherwise type from the SQL context or the magnitude of the number.
    value = param.get("value", {})
    if "stringValue" in value:
        return _POSTGRES_HINT_TYPES.get(param.get("typeHint"), "text")
    if "longValue" in value:
        return "bigint"
    if "doubleValue" in value:
        return "double precision"
    # psycopg2 already adapts bool and bytes as boolean and bytea.
    return None


def _substitute_named_params(sql, parameters, engine):
    """Rewrite :name placeholders to DB-API %(name)s in a single pass.

    AWS treats each :name as a distinct token, so a naive substring replace of
    ":1" corrupts ":10" (the repro in #957). Matching whole tokens once, left to
    right, makes them distinct regardless of length or order, leaves a "::type"
    cast intact, and passes through any ":word" that is not a supplied parameter
    (so it reaches the engine unchanged instead of becoming a bad placeholder).
    """
    if not parameters:
        return sql
    placeholders = {}
    for param in parameters:
        name = param.get("name")
        if name:
            placeholder = f"%({name})s"
            if engine in ("postgres", "aurora-postgresql"):
                pg_type = _postgres_parameter_type(param)
                if pg_type:
                    placeholder = f"CAST({placeholder} AS {pg_type})"
            placeholders[name] = placeholder
    return _RE_NAMED_PARAM.sub(lambda m: placeholders.get(m[1], m[0]), sql)


def _convert_parameters(parameters):
    """Convert RDS Data API parameters to DB-API named params dict."""
    if not parameters:
        return {}
    result = {}
    for param in parameters:
        name = param.get("name")
        if not name:
            continue
        value = param.get("value", {})
        if "isNull" in value and value["isNull"]:
            result[name] = None
        elif "stringValue" in value:
            result[name] = value["stringValue"]
        elif "longValue" in value:
            result[name] = value["longValue"]
        elif "doubleValue" in value:
            result[name] = value["doubleValue"]
        elif "booleanValue" in value:
            result[name] = value["booleanValue"]
        elif "blobValue" in value:
            import base64
            result[name] = base64.b64decode(value["blobValue"])
        else:
            result[name] = None
    return result


async def handle_request(method, path, headers, body, query_params):
    """Route RDS Data API requests by path."""
    try:
        data = json.loads(body) if body else {}
    except (json.JSONDecodeError, TypeError):
        return _error("BadRequestException", "Invalid JSON in request body")

    handlers = {
        "/Execute": _execute_statement,
        "/BeginTransaction": _begin_transaction,
        "/CommitTransaction": _commit_transaction,
        "/RollbackTransaction": _rollback_transaction,
        "/BatchExecute": _batch_execute_statement,
    }

    handler = handlers.get(path)
    if not handler:
        return _error("BadRequestException", f"Unknown RDS Data API path: {path}")
    # A SQL lock wait can depend on a *different HTTP request* committing or
    # rolling back. The shared bounded pool can deadlock in exactly the same
    # way as the event loop when all its workers wait for those requests.
    # Preserve request ContextVars and keep the worker alive through cancellation.
    return await run_reentrant(handler, data, thread_name="ministack-rds-data")


def _execute_statement(data):
    resource_arn = data.get("resourceArn")
    secret_arn = data.get("secretArn")
    sql = data.get("sql")
    database = data.get("database")
    txn_id = data.get("transactionId")
    parameters = data.get("parameters", [])
    include_metadata = data.get("includeResultMetadata", False)

    if not resource_arn:
        return _error("BadRequestException", "resourceArn is required")
    if not secret_arn:
        return _error("BadRequestException", "secretArn is required")
    if not sql:
        return _error("BadRequestException", "sql is required")

    instance, engine, cluster = _resolve_target(resource_arn)
    endpoint_error = _validate_http_endpoint_enabled(cluster, resource_arn)
    if endpoint_error:
        return endpoint_error
    if not instance:
        return _cluster_resolution_error(resource_arn, engine)
    secret_user, password, secret_error = _require_secret_credentials(secret_arn)
    if secret_error:
        return secret_error
    time_error = _validate_time_parameters([parameters])
    if time_error:
        return time_error

    conn = None
    txn = None
    if txn_id:
        txn, error = _claim_transaction(txn_id, resource_arn)
        if error:
            return error
        conn = txn["conn"]

    # Keep stub mode for intentional mock environments only. Once RDS has a
    # real container-backed endpoint, connection failures must surface as
    # transient errors instead of acknowledging writes that never reached MySQL.
    # A supplied transactionId is validated first and always uses its bound
    # connection; stub mode is only available to non-transactional requests.
    if not txn_id and not _has_real_endpoint(instance):
        logger.info("No endpoint for %s, using stub mode", resource_arn)
        with _lock:
            return _stub_execute(resource_arn, sql)

    own_conn = False
    cursor = None
    try:
        # Convert parameters inside the lease's cleanup boundary as well.
        params = _convert_parameters(parameters)
        exec_sql = _substitute_named_params(sql, parameters, engine)
        if conn is None:
            conn = _connect(instance, engine, database, password,
                            username=secret_user)
            own_conn = True

        cursor = conn.cursor()
        cursor.execute(exec_sql, params or None)

        updated = max(cursor.rowcount, 0)
        if engine in ("postgres", "aurora-postgresql"):
            status = getattr(cursor, "statusmessage", None)
            command = status.split()[:1] if isinstance(status, str) else []
            # psycopg2 counts returned rows for SELECT, not affected rows.
            # Use the command tag, not SQL text or description: DML RETURNING
            # also returns rows. This is not an audit of side effects in CTEs.
            if command == ["SELECT"]:
                updated = 0

        response = {
            "numberOfRecordsUpdated": updated,
            "generatedFields": _generated_fields(cursor, engine),
        }

        if cursor.description:
            rows = cursor.fetchall()
            records = []
            for row in rows:
                record = [_field_value(val) for val in row]
                records.append(record)
            response["records"] = records

            if include_metadata:
                response["columnMetadata"] = _column_metadata(
                    cursor.description, engine)
        else:
            response["records"] = []

        return json_response(response)

    except ImportError as e:
        return _error("BadRequestException", str(e))
    except Exception as e:
        return _sql_execution_error(e)
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        if txn is not None:
            _release_transaction(txn_id, txn)
        elif own_conn:
            _close_connection(conn)


def _begin_transaction(data):
    with _lock:
        generation = _generation
    resource_arn = data.get("resourceArn")
    secret_arn = data.get("secretArn")
    database = data.get("database")

    if not resource_arn:
        return _error("BadRequestException", "resourceArn is required")
    if not secret_arn:
        return _error("BadRequestException", "secretArn is required")

    instance, engine, cluster = _resolve_target(resource_arn)
    endpoint_error = _validate_http_endpoint_enabled(cluster, resource_arn)
    if endpoint_error:
        return endpoint_error
    if not instance:
        return _cluster_resolution_error(resource_arn, engine)

    secret_user, password, secret_error = _require_secret_credentials(secret_arn)
    if secret_error:
        return secret_error

    conn = None
    try:
        conn = _connect(instance, engine, database, password,
                        username=secret_user)
        if "mysql" in engine or "aurora-mysql" in engine:
            conn.autocommit(False)
        else:
            conn.autocommit = False
    except ImportError as e:
        if conn is not None:
            _close_connection(conn)
        return _error("BadRequestException", str(e))
    except Exception as e:
        if conn is not None:
            _close_connection(conn)
        return _sql_execution_error(e)

    txn_id = str(uuid.uuid4())
    with _lock:
        stale = generation != _generation
        if not stale:
            _transactions[txn_id] = {
                "conn": conn,
                "engine": engine,
                "resourceArn": resource_arn,
                "database": database,
            }
    if stale:
        _close_connection(conn)
        return _transient_database_error("Database state was reset while beginning the transaction")

    return json_response({"transactionId": txn_id})


def _commit_transaction(data):
    return _complete_transaction(data, "commit")


def _rollback_transaction(data):
    return _complete_transaction(data, "rollback")


def _complete_transaction(data, operation):
    txn_id = data.get("transactionId")
    if not txn_id:
        return _error("BadRequestException", "transactionId is required")
    resource_arn = data.get("resourceArn")
    secret_arn = data.get("secretArn")
    if not resource_arn:
        return _error("BadRequestException", "resourceArn is required")
    if not secret_arn:
        return _error("BadRequestException", "secretArn is required")

    instance, engine, cluster = _resolve_target(resource_arn)
    endpoint_error = _validate_http_endpoint_enabled(cluster, resource_arn)
    if endpoint_error:
        return endpoint_error
    if not instance:
        return _cluster_resolution_error(resource_arn, engine)
    _secret_user, _password, secret_error = _require_secret_credentials(secret_arn)
    if secret_error:
        return secret_error

    txn, error = _claim_transaction(txn_id, resource_arn, completing=True)
    if error:
        return error

    try:
        getattr(txn["conn"], operation)()
    except Exception as e:
        return _error("BadRequestException", f"{operation.capitalize()} failed: {e}")
    finally:
        _release_transaction(txn_id, txn, completed=True)

    status = "Transaction Committed" if operation == "commit" else "Transaction Rolled Back"
    return json_response({"transactionStatus": status})


def _batch_execute_statement(data):
    resource_arn = data.get("resourceArn")
    secret_arn = data.get("secretArn")
    sql = data.get("sql")
    parameter_sets = data.get("parameterSets", [])
    database = data.get("database")
    txn_id = data.get("transactionId")

    if not resource_arn:
        return _error("BadRequestException", "resourceArn is required")
    if not secret_arn:
        return _error("BadRequestException", "secretArn is required")
    if not sql:
        return _error("BadRequestException", "sql is required")

    instance, engine, cluster = _resolve_target(resource_arn)
    endpoint_error = _validate_http_endpoint_enabled(cluster, resource_arn)
    if endpoint_error:
        return endpoint_error
    if not instance:
        return _cluster_resolution_error(resource_arn, engine)

    secret_user, password, secret_error = _require_secret_credentials(secret_arn)
    if secret_error:
        return secret_error
    time_error = _validate_time_parameters(parameter_sets)
    if time_error:
        return time_error

    own_conn = False
    conn = None
    txn = None
    cursor = None
    try:
        if txn_id:
            txn, error = _claim_transaction(txn_id, resource_arn)
            if error:
                return error
            conn = txn["conn"]
        else:
            conn = _connect(instance, engine, database, password,
                            username=secret_user)
            own_conn = True

        cursor = conn.cursor()
        update_results = []

        if not parameter_sets:
            cursor.execute(sql)
            update_results.append({"generatedFields": _generated_fields(cursor, engine)})
        else:
            for param_set in parameter_sets:
                params = _convert_parameters(param_set)
                exec_sql = _substitute_named_params(sql, param_set, engine)
                cursor.execute(exec_sql, params or None)
                update_results.append({"generatedFields": _generated_fields(cursor, engine)})

        return json_response({"updateResults": update_results})

    except ImportError as e:
        return _error("BadRequestException", str(e))
    except Exception as e:
        return _sql_execution_error(e)
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        if txn is not None:
            _release_transaction(txn_id, txn)
        elif own_conn:
            _close_connection(conn)


def reset():
    global _generation
    with _lock:
        _generation += 1
        idle = []
        for txn in _transactions.values():
            txn["discard"] = True
            if not txn.get("busy"):
                idle.append(txn["conn"])
        _transactions.clear()
        _stub_databases.clear()
        _stub_users.clear()
        _stub_grants.clear()
    for conn in idle:
        _close_connection(conn)


def get_state() -> dict:
    return {}


def load_persisted_state(data: dict) -> None:
    pass
