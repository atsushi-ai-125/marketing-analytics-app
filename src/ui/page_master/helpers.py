"""画面 R-2（講座・目標管理）の定数・日付変換・署名ハッシュ生成ヘルパー。"""

from __future__ import annotations

from datetime import date, datetime
import hashlib
import json

import pandas as pd

from src.ingestion.master_service import (
    FieldDiff,
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_UPCOMING,
)

MODE_EDIT = "✏️ 登録済みを編集"
MODE_ADD = "➕ 新しい講座・募集回を追加"

ADD_SUBMODE_EXISTING = "既存講座の次の募集回を追加"
ADD_SUBMODE_NEW = "新しい講座を初回登録"

_LIFECYCLE_BADGE: dict[str, str] = {
    LIFECYCLE_ACTIVE: "🟢 募集中",
    LIFECYCLE_UPCOMING: "⚪ 募集前",
    LIFECYCLE_COMPLETED: "⚫ 終了",
}


def _to_date(date_str: str) -> date:
    return datetime.strptime(str(date_str), "%Y-%m-%d").date()


def _format_date_input(val: object) -> str:
    """st.date_input の戻り値（date または空欄時 None）を安全に YYYY-MM-DD / 空文字へ変換する。"""
    if isinstance(val, datetime):
        return val.date().strftime("%Y-%m-%d")
    if isinstance(val, date):
        return val.strftime("%Y-%m-%d")
    return ""


def _build_warning_ack_signature(diffs: list[FieldDiff], warnings: list[str]) -> str:
    """確認済み差分と警告内容に一意に紐づく署名ハッシュを生成する。"""
    payload = json.dumps(
        {
            "diffs": [(d.field_key, d.before_display, d.after_display) for d in diffs],
            "warnings": list(warnings),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _build_overview_signature(overview_df: pd.DataFrame) -> str:
    """一覧テーブルの募集回ID順列に紐づく署名ハッシュ（行追加・削除・並替で選択を安全リセット）。"""
    if overview_df.empty:
        return "empty"
    raw = ",".join(overview_df["term_id"].astype(str).tolist())
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]


def _format_budget_hint(target_apps: int, budget_jpy: int) -> str:
    unit = (
        f"（1 申込あたりの予算目安: ¥{round(budget_jpy / target_apps):,}）"
        if target_apps > 0 and budget_jpy > 0
        else ""
    )
    return f"入力中: **¥{budget_jpy:,}** {unit}"
