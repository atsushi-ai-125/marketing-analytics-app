"""SQLite リポジトリ共通型・UPSERT キー集計・基準日／DB サマリー取得。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path

from src.db.schema import (
    DEFAULT_DB_PATH,
    get_read_transaction,
    init_db,
)

JST = timezone(timedelta(hours=9))


def bump_source_generation_in_conn(conn) -> None:
    """分析元テーブルの実更新と同一トランザクションで単調増加世代カウンタを更新する。"""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_generation_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            generation INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        INSERT INTO source_generation_state (id, generation) VALUES (1, 1)
        ON CONFLICT(id) DO UPDATE SET generation = generation + 1
        """
    )


@dataclass(frozen=True)
class UpsertStats:
    """UPSERT 実行結果の件数サマリー。"""

    total_rows: int
    inserted_rows: int
    updated_rows: int


def _count_existing_keys(
    conn,
    table: str,
    key_columns: tuple[str, ...],
    key_tuples: list[tuple],
) -> int:
    """指定キーのうち既存テーブルに存在する件数を高速に数える（挿入／更新の内訳表示用）。"""
    if not key_tuples:
        return 0
    cols_expr = ", ".join(key_columns)
    if key_columns[0] == "date":
        dates = [str(k[0]) for k in key_tuples]
        min_d, max_d = min(dates), max(dates)
        rows = conn.execute(
            f"SELECT {cols_expr} FROM {table} WHERE date >= ? AND date <= ?",
            (min_d, max_d),
        ).fetchall()
    else:
        rows = conn.execute(f"SELECT {cols_expr} FROM {table}").fetchall()
    existing_keys = {tuple(row) for row in rows}
    if not existing_keys:
        return 0
    return sum(1 for k in key_tuples if k in existing_keys)


def get_source_max_dates_in_conn(conn) -> dict[str, str | None]:
    """既存コネクションからデータ源ごとの業務有効最新日（マスタ紐づきかつ募集期間内）を高速取得する。

    未登録 term_id・未紐づけ LP・募集期間外の異常未来日（例: 2036-01-01）が基準日や
    募集回ステータス（募集中／終了）を汚染しないよう、course_master に紐づく募集期間内レコードのみを
    業務基準日の算出対象とする。該当レコードが 0 件のデータ源は None を返す。
    """
    has_master = conn.execute("SELECT EXISTS(SELECT 1 FROM course_master)").fetchone()[0]
    if not has_master:
        return {
            "applications_daily": None,
            "ga4_daily": None,
            "ads_daily": None,
        }

    # マスタ紐づき かつ 募集期間内（CROSS JOIN + 複合インデックスレンジ検索）
    app_row = conn.execute(
        """
        SELECT MAX(a.date)
        FROM course_master m
        CROSS JOIN applications_daily a
        WHERE a.term_id = m.term_id
          AND a.course_id = m.course_id
          AND a.date >= m.recruitment_start
          AND a.date <= m.recruitment_end
        """
    ).fetchone()
    ga4_row = conn.execute(
        """
        SELECT MAX(g.date)
        FROM course_master m
        CROSS JOIN ga4_daily g
        WHERE g.landing_page = m.landing_page
          AND g.date >= m.recruitment_start
          AND g.date <= m.recruitment_end
        """
    ).fetchone()
    ad_row = conn.execute(
        """
        SELECT MAX(d.date)
        FROM course_master m
        CROSS JOIN ads_daily d
        WHERE d.term_id = m.term_id
          AND d.course_id = m.course_id
          AND d.date >= m.recruitment_start
          AND d.date <= m.recruitment_end
        """
    ).fetchone()

    return {
        "applications_daily": str(app_row[0]) if app_row and app_row[0] else None,
        "ga4_daily": str(ga4_row[0]) if ga4_row and ga4_row[0] else None,
        "ads_daily": str(ad_row[0]) if ad_row and ad_row[0] else None,
    }


def get_reference_date_in_conn(conn) -> str | None:
    """既存コネクションから安全な基準日（マスタ紐づき有効実績の最新日）を取得する。"""
    source_max = get_source_max_dates_in_conn(conn)
    dates = [d for d in source_max.values() if d]
    return max(dates) if dates else None


def get_reference_date(db_path: Path | str = DEFAULT_DB_PATH) -> str | None:
    """取り込み済みデータ内の安全な基準日（マスタ紐づき募集期間内実績の最新日）を取得する。"""
    init_db(db_path)
    with get_read_transaction(db_path) as conn:
        return get_reference_date_in_conn(conn)


def get_database_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, object]:
    """各テーブルの件数・日付範囲・安全な基準日・データ源別最新日・最終取込日時を同一スナップショットで返す。"""
    init_db(db_path)
    tables_info: dict[str, dict[str, object]] = {}
    with get_read_transaction(db_path) as conn:
        cm_count = conn.execute("SELECT COUNT(*) FROM course_master").fetchone()[0]
        cm_range = conn.execute(
            "SELECT MIN(recruitment_start), MAX(recruitment_end) FROM course_master"
        ).fetchone()
        tables_info["course_master"] = {
            "rows": cm_count,
            "min_date": cm_range[0],
            "max_date": cm_range[1],
        }
        for table in ("ga4_daily", "ads_daily", "applications_daily"):
            # COUNT(*) と MIN(date)/MAX(date) を分離することで、
            # MIN/MAX は PK 先頭列のインデックス端検索 O(log N)、COUNT(*) は最軽量インデックス走査になる
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            min_d = conn.execute(f"SELECT MIN(date) FROM {table}").fetchone()[0]
            max_d = conn.execute(f"SELECT MAX(date) FROM {table}").fetchone()[0]
            tables_info[table] = {"rows": cnt, "min_date": min_d, "max_date": max_d}
        source_max_dates = get_source_max_dates_in_conn(conn)
        last_log = conn.execute(
            """
            SELECT imported_at
            FROM import_logs
            WHERE status IN ('success', 'warning')
              AND dataset_type != 'cross_check'
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        last_imported_at = last_log[0] if last_log else None

    valid_max_dates = [d for d in source_max_dates.values() if d]
    ref_date = max(valid_max_dates) if valid_max_dates else None
    return {
        "tables": tables_info,
        "source_max_dates": source_max_dates,
        "reference_date": ref_date,
        "last_imported_at": last_imported_at,
        "has_core_data": (
            tables_info["course_master"]["rows"] > 0
            and (
                tables_info["applications_daily"]["rows"] > 0
                or tables_info["ga4_daily"]["rows"] > 0
            )
        ),
    }
