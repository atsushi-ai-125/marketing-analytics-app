"""アラート検知・通知履歴（alert_history）の永続化・照会リポジトリ。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db.repository.common import JST, bump_source_generation_in_conn
from src.db.schema import DEFAULT_DB_PATH, get_connection, get_write_transaction


ALERT_HISTORY_COLUMNS: list[str] = [
    "id",
    "detected_at",
    "reference_date",
    "fingerprint",
    "rule_id",
    "severity",
    "term_id",
    "course_name",
    "scope_label",
    "metric_name",
    "metric_badge",
    "current_value",
    "baseline_value",
    "summary_text",
    "detail_json",
    "delivery_mode",
    "delivery_status",
    "delivery_error",
    "acknowledged",
]


def insert_alert_history_records(
    records: Iterable[dict[str, object]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[int]:
    """複数のアラート履歴レコードを 1 つの書き込みトランザクションで保存し、採番 ID 群を返す。"""
    rows = list(records)
    if not rows:
        return []

    now_iso = datetime.now(JST).isoformat(timespec="seconds")
    with get_write_transaction(db_path) as conn:
        return insert_alert_history_records_in_conn(conn, rows, default_detected_at=now_iso)


def insert_alert_history_records_in_conn(
    conn,
    records: Iterable[dict[str, object]],
    *,
    default_detected_at: str | None = None,
) -> list[int]:
    """既存トランザクション内で複数のアラート履歴レコードを保存し、採番 ID 群を返す。"""
    rows = list(records)
    if not rows:
        return []

    now_iso = default_detected_at or datetime.now(JST).isoformat(timespec="seconds")
    inserted_ids: list[int] = []
    sql = """
        INSERT INTO alert_history (
            detected_at, reference_date, fingerprint, rule_id, severity,
            term_id, course_name, scope_label, metric_name, metric_badge,
            current_value, baseline_value, summary_text, detail_json,
            delivery_mode, delivery_status, delivery_error, acknowledged
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    cur = conn.cursor()
    for rec in rows:
        cur.execute(
            sql,
            (
                str(rec.get("detected_at") or now_iso),
                str(rec["reference_date"]),
                str(rec["fingerprint"]),
                str(rec["rule_id"]),
                str(rec["severity"]),
                str(rec["term_id"]),
                str(rec["course_name"]),
                str(rec["scope_label"]),
                str(rec["metric_name"]),
                str(rec["metric_badge"]),
                rec.get("current_value"),
                rec.get("baseline_value"),
                str(rec["summary_text"]),
                str(rec.get("detail_json") or "{}"),
                str(rec["delivery_mode"]),
                str(rec["delivery_status"]),
                rec.get("delivery_error"),
                int(bool(rec.get("acknowledged", False))),
            ),
        )
        inserted_ids.append(int(cur.lastrowid))
    if inserted_ids:
        bump_source_generation_in_conn(conn)
    return inserted_ids


def load_latest_notified_by_fingerprint_in_conn(
    conn,
    *,
    delivery_modes: tuple[str, ...] = ("slack",),
    delivery_statuses: tuple[str, ...] = ("sent", "sending"),
    max_reference_date: str | None = None,
) -> dict[str, dict[str, str]]:
    """既存トランザクション内で fingerprint ごとの直近通知（または送信予約）記録を取得する。"""
    if not delivery_modes or not delivery_statuses:
        return {}

    mode_placeholders = ", ".join(["?"] * len(delivery_modes))
    status_placeholders = ", ".join(["?"] * len(delivery_statuses))
    params: list[object] = [*delivery_modes, *delivery_statuses]

    date_cond = ""
    if max_reference_date is not None:
        date_cond = "AND reference_date <= ?"
        params.append(str(max_reference_date))

    sql = f"""
        SELECT fingerprint, reference_date, severity, detected_at, delivery_mode, delivery_status
        FROM alert_history
        WHERE delivery_mode IN ({mode_placeholders})
          AND delivery_status IN ({status_placeholders})
          {date_cond}
        ORDER BY reference_date DESC, id DESC
    """
    rows = conn.execute(sql, params).fetchall()

    latest: dict[str, dict[str, str]] = {}
    for r in rows:
        fp = str(r["fingerprint"])
        if fp not in latest:
            latest[fp] = {
                "fingerprint": fp,
                "reference_date": str(r["reference_date"]),
                "severity": str(r["severity"]),
                "detected_at": str(r["detected_at"]),
                "delivery_mode": str(r["delivery_mode"]),
                "delivery_status": str(r["delivery_status"]),
            }
    return latest


def update_alert_delivery_results(
    updates: Iterable[tuple[int, str, str, str | None]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """送信予約済みアラート履歴の delivery_mode / delivery_status / delivery_error を一括確定する。"""
    items = list(updates)
    if not items:
        return 0
    with get_write_transaction(db_path) as conn:
        cur = conn.cursor()
        updated = 0
        for row_id, d_mode, d_status, d_err in items:
            cur.execute(
                """
                UPDATE alert_history
                SET delivery_mode = ?, delivery_status = ?, delivery_error = ?
                WHERE id = ?
                """,
                (str(d_mode), str(d_status), d_err, int(row_id)),
            )
            updated += cur.rowcount
        if updated > 0:
            bump_source_generation_in_conn(conn)
    return updated


def load_alert_history(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    limit: int = 100,
    severity: str | None = None,
    rule_id: str | None = None,
    term_id: str | None = None,
    delivery_status: str | None = None,
    only_unacknowledged: bool = False,
) -> pd.DataFrame:
    """アラート検知・通知履歴を最新順で取得する。"""
    conditions: list[str] = []
    params: list[object] = []

    if severity:
        conditions.append("severity = ?")
        params.append(str(severity))
    if rule_id:
        conditions.append("rule_id = ?")
        params.append(str(rule_id))
    if term_id:
        conditions.append("term_id = ?")
        params.append(str(term_id))
    if delivery_status:
        conditions.append("delivery_status = ?")
        params.append(str(delivery_status))
    if only_unacknowledged:
        conditions.append("acknowledged = 0")

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
        SELECT {", ".join(ALERT_HISTORY_COLUMNS)}
        FROM alert_history
        {where_sql}
        ORDER BY reference_date DESC, id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        return pd.DataFrame(columns=ALERT_HISTORY_COLUMNS)
    return pd.DataFrame([dict(r) for r in rows], columns=ALERT_HISTORY_COLUMNS)


def load_latest_notified_by_fingerprint(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    delivery_modes: tuple[str, ...] = ("slack",),
    delivery_statuses: tuple[str, ...] = ("sent", "sending"),
    max_reference_date: str | None = None,
) -> dict[str, dict[str, str]]:
    """クールダウン・エスカレーション判定用に、fingerprint ごとの直近通知記録を取得する。"""
    with get_connection(db_path) as conn:
        return load_latest_notified_by_fingerprint_in_conn(
            conn,
            delivery_modes=delivery_modes,
            delivery_statuses=delivery_statuses,
            max_reference_date=max_reference_date,
        )


def update_alert_acknowledged(
    alert_id: int,
    acknowledged: bool,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """指定 ID のアラート履歴の確認済みフラグを更新する。"""
    with get_write_transaction(db_path) as conn:
        cur = conn.execute(
            "UPDATE alert_history SET acknowledged = ? WHERE id = ?",
            (1 if acknowledged else 0, int(alert_id)),
        )
        updated = cur.rowcount > 0
        if updated:
            bump_source_generation_in_conn(conn)
        return updated


def count_unacknowledged_alerts(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    reference_date: str | None = None,
) -> dict[str, int]:
    """未確認アラートの重要度別件数（最新基準日または全期間）を軽量取得する。

    同一 fingerprint（指定基準日内、または全期間最新）で注意→緊急へ昇格した場合も、
    最新履歴（reference_date DESC, id DESC）の 1 件のみを採用して重複計上を防ぐ。
    """
    params: list[object] = []
    date_cond = ""
    if reference_date is not None:
        date_cond = "AND reference_date = ?"
        params.append(str(reference_date))

    sql = f"""
        SELECT latest.severity, COUNT(*) AS cnt
        FROM (
            SELECT
                severity,
                acknowledged,
                ROW_NUMBER() OVER (
                    PARTITION BY fingerprint
                    ORDER BY reference_date DESC, id DESC
                ) AS rn
            FROM alert_history
            WHERE delivery_status IN ('sent', 'previewed', 'recorded', 'failed', 'sending')
              {date_cond}
        ) AS latest
        WHERE latest.rn = 1
          AND latest.acknowledged = 0
        GROUP BY latest.severity
    """
    counts = {"critical": 0, "warning": 0}
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    for r in rows:
        sev = str(r["severity"])
        if sev in counts:
            counts[sev] = int(r["cnt"])
    return counts
