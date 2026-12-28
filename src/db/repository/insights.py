"""O-2 インサイト要約（insight_summaries）永続化・独立鮮度管理・世代保護保存リポジトリ。

`src/ui/components/cache.py` の DB ファイル全体トークンは要約保存自体で変化してしまうため使用せず、
分析元 5 テーブルの実更新と同一トランザクションで単調増加する `source_generation_state` カウンタと
アラート設定 TOML（明示パス → MARKETING_APP_ALERT_CONFIG → 既定値）のみから O(1) で世代ハッシュを算出する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from src.db.repository.common import JST
from src.db.schema import (
    DEFAULT_DB_PATH,
    get_read_transaction,
    get_write_transaction,
    init_db,
)

# DB 層から上位層（src.alerts）への逆依存を避けつつ、同一の環境変数・既定パス規約を共有する
ALERT_CONFIG_ENV_VAR = "MARKETING_APP_ALERT_CONFIG"
DEFAULT_ALERT_CONFIG_PATH = Path("config/alert_rules.toml")


@dataclass(frozen=True)
class StoredInsightRecord:
    """SQLite `insight_summaries` に永続化される 1 レコード。"""

    scope_type: str
    scope_key: str
    reference_date: str
    source_generation: str
    fact_pack_hash: str
    config_version: str
    prompt_version: str
    model_id: str
    generation_mode: str
    severity: str
    summary_json: str
    rendered_json: str
    verification_json: str
    fact_pack_json: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    retry_count: int
    fallback_reason: str | None
    created_at: str

    def summary_dict(self) -> dict[str, Any]:
        return json.loads(self.summary_json)

    def rendered_dict(self) -> dict[str, Any]:
        return json.loads(self.rendered_json)

    def verification_dict(self) -> dict[str, Any]:
        return json.loads(self.verification_json)

    def fact_pack_dict(self) -> dict[str, Any]:
        return json.loads(self.fact_pack_json)


@dataclass(frozen=True)
class InsightSaveResult:
    """世代チェック付き保存の実行結果。"""

    saved: bool
    reason: str  # "saved" | "stale_source_generation" | "newer_record_exists"
    latest_source_generation: str


def resolve_alert_config_path(alert_config_path: Path | str | None = None) -> Path:
    """アラート設定 TOML パスを解決する（明示パス → MARKETING_APP_ALERT_CONFIG → 既定パス）。"""
    if alert_config_path is not None:
        return Path(alert_config_path)
    env_val = os.getenv(ALERT_CONFIG_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_ALERT_CONFIG_PATH


def _hash_alert_config_file(alert_config_path: Path | str | None = None) -> str:
    """解決済みアラート設定 TOML ファイル内容の SHA-256（先頭 16 桁）を返す。"""
    path = resolve_alert_config_path(alert_config_path)
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def compute_source_generation_in_conn(
    conn: sqlite3.Connection,
    *,
    alert_config_path: Path | str | None = None,
) -> str:
    """単調増加世代カウンタ＋アラート設定のみから O(1) で独立世代ハッシュ（SHA-256 先頭 16 桁）を算出する。

    `insight_summaries` および `import_logs` の書込はカウンタを変えないため、
    要約保存や不正 CSV のエラーログ追記では鮮度が失効しない。
    """
    row = conn.execute("SELECT generation FROM source_generation_state WHERE id = 1").fetchone()
    db_generation = int(row[0]) if row is not None else 0
    snapshot = {
        "db_generation": db_generation,
        "alert_config_sha": _hash_alert_config_file(alert_config_path),
    }
    canonical = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_source_generation(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    alert_config_path: Path | str | None = None,
) -> str:
    """単一読み取りトランザクションで独立世代ハッシュを O(1) 算出する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        return compute_source_generation_in_conn(conn, alert_config_path=alert_config_path)


def _row_to_stored_record(row: sqlite3.Row) -> StoredInsightRecord:
    return StoredInsightRecord(
        scope_type=str(row["scope_type"]),
        scope_key=str(row["scope_key"]),
        reference_date=str(row["reference_date"]),
        source_generation=str(row["source_generation"]),
        fact_pack_hash=str(row["fact_pack_hash"]),
        config_version=str(row["config_version"]),
        prompt_version=str(row["prompt_version"]),
        model_id=str(row["model_id"]),
        generation_mode=str(row["generation_mode"]),
        severity=str(row["severity"]),
        summary_json=str(row["summary_json"]),
        rendered_json=str(row["rendered_json"]),
        verification_json=str(row["verification_json"]),
        fact_pack_json=str(row["fact_pack_json"]),
        latency_ms=int(row["latency_ms"]),
        input_tokens=int(row["input_tokens"]),
        output_tokens=int(row["output_tokens"]),
        retry_count=int(row["retry_count"]),
        fallback_reason=str(row["fallback_reason"]) if row["fallback_reason"] is not None else None,
        created_at=str(row["created_at"]),
    )


def load_insight_summary_in_conn(
    conn: sqlite3.Connection,
    *,
    scope_type: str,
    scope_key: str,
    reference_date: str,
) -> StoredInsightRecord | None:
    """既存コネクションから指定キーの保存済みインサイト要約を 1 件取得する。"""
    row = conn.execute(
        """
        SELECT scope_type, scope_key, reference_date, source_generation, fact_pack_hash,
               config_version, prompt_version, model_id, generation_mode, severity,
               summary_json, rendered_json, verification_json, fact_pack_json,
               latency_ms, input_tokens, output_tokens, retry_count, fallback_reason, created_at
        FROM insight_summaries
        WHERE scope_type = ? AND scope_key = ? AND reference_date = ?
        """,
        (scope_type, scope_key, reference_date),
    ).fetchone()
    return _row_to_stored_record(row) if row is not None else None


def load_insight_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    scope_type: str,
    scope_key: str,
    reference_date: str,
) -> StoredInsightRecord | None:
    """指定スコープ・基準日の保存済みインサイト要約を取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        return load_insight_summary_in_conn(
            conn,
            scope_type=scope_type,
            scope_key=scope_key,
            reference_date=reference_date,
        )


def load_insight_summary_with_generation(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    scope_type: str,
    scope_key: str,
    reference_date: str,
    alert_config_path: Path | str | None = None,
) -> tuple[StoredInsightRecord | None, str]:
    """保存済みインサイト要約と最新の独立世代ハッシュを同一スナップショットで取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        record = load_insight_summary_in_conn(
            conn,
            scope_type=scope_type,
            scope_key=scope_key,
            reference_date=reference_date,
        )
        current_gen = compute_source_generation_in_conn(conn, alert_config_path=alert_config_path)
    return record, current_gen


def load_insight_summaries_for_date(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str,
) -> list[StoredInsightRecord]:
    """指定基準日の保存済みインサイト要約一覧を取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        rows = conn.execute(
            """
            SELECT scope_type, scope_key, reference_date, source_generation, fact_pack_hash,
                   config_version, prompt_version, model_id, generation_mode, severity,
                   summary_json, rendered_json, verification_json, fact_pack_json,
                   latency_ms, input_tokens, output_tokens, retry_count, fallback_reason, created_at
            FROM insight_summaries
            WHERE reference_date = ?
            ORDER BY CASE WHEN scope_type = 'overall' THEN 0 ELSE 1 END, scope_key ASC
            """,
            (reference_date,),
        ).fetchall()
    return [_row_to_stored_record(r) for r in rows]


def _parse_iso_timestamp(ts: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=JST)
    except ValueError:
        return None


def _is_existing_strictly_newer(existing_ts: str, new_ts: str) -> bool:
    ex_dt = _parse_iso_timestamp(existing_ts)
    nw_dt = _parse_iso_timestamp(new_ts)
    if ex_dt is not None and nw_dt is not None:
        return ex_dt > nw_dt
    return existing_ts > new_ts


def save_insight_summary_if_current(
    record: StoredInsightRecord,
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    alert_config_path: Path | str | None = None,
) -> InsightSaveResult:
    """BEGIN IMMEDIATE で世代・要求開始時刻を再検証し、最新世代かつ後発優先で原子的に保存する。"""
    init_db(db_path)
    with get_write_transaction(db_path) as conn:
        latest_gen = compute_source_generation_in_conn(conn, alert_config_path=alert_config_path)
        if latest_gen != record.source_generation:
            return InsightSaveResult(
                saved=False,
                reason="stale_source_generation",
                latest_source_generation=latest_gen,
            )

        existing = conn.execute(
            """
            SELECT source_generation, created_at
            FROM insight_summaries
            WHERE scope_type = ? AND scope_key = ? AND reference_date = ?
            """,
            (record.scope_type, record.scope_key, record.reference_date),
        ).fetchone()
        if (
            existing is not None
            and str(existing["source_generation"]) == record.source_generation
            and _is_existing_strictly_newer(str(existing["created_at"]), record.created_at)
        ):
            return InsightSaveResult(
                saved=False,
                reason="newer_record_exists",
                latest_source_generation=latest_gen,
            )

        conn.execute(
            """
            INSERT OR REPLACE INTO insight_summaries (
                scope_type, scope_key, reference_date, source_generation, fact_pack_hash,
                config_version, prompt_version, model_id, generation_mode, severity,
                summary_json, rendered_json, verification_json, fact_pack_json,
                latency_ms, input_tokens, output_tokens, retry_count, fallback_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.scope_type,
                record.scope_key,
                record.reference_date,
                record.source_generation,
                record.fact_pack_hash,
                record.config_version,
                record.prompt_version,
                record.model_id,
                record.generation_mode,
                record.severity,
                record.summary_json,
                record.rendered_json,
                record.verification_json,
                record.fact_pack_json,
                int(record.latency_ms),
                int(record.input_tokens),
                int(record.output_tokens),
                int(record.retry_count),
                record.fallback_reason,
                record.created_at,
            ),
        )
    return InsightSaveResult(
        saved=True,
        reason="saved",
        latest_source_generation=latest_gen,
    )
