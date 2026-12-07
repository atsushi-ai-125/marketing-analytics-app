"""空 DB ガイド・基準日未確定ガイド・データ源別最新日差の案内コンポーネント。"""

from __future__ import annotations

from typing import Callable

import streamlit as st


def render_empty_db_guide(on_go_import: Callable[[], None]) -> None:
    """DB が空の初期状態で表示する親切な案内画面。"""
    st.info(
        "まだデータが取り込まれていません。まずは **「📥 データ取り込み」** 画面から "
        "4 種類の CSV（`course_master.csv`, `ga4_daily.csv`, `ads_daily.csv`, `applications_daily.csv`）を"
        "アップロードしてください。"
    )
    if st.button("📥 データ取り込み画面へ移動する", type="primary"):
        on_go_import()
        st.rerun()


def render_missing_reference_date_guide(
    on_go_import: Callable[[], None],
    summary: dict[str, object] | None = None,
) -> None:
    """マスタと実績テーブルに行はあるが、マスタ紐づきかつ募集期間内の有効実績が 0 件で基準日を確定できない際のガイド。"""
    tables_info: dict[str, dict[str, object]] = (
        summary.get("tables", {}) if isinstance(summary, dict) else {}  # type: ignore[assignment]
    )
    raw_counts = []
    for tbl, label in (
        ("applications_daily", "申込"),
        ("ga4_daily", "GA4"),
        ("ads_daily", "広告"),
    ):
        rows = int(tables_info.get(tbl, {}).get("rows", 0)) if tables_info else 0
        if rows > 0:
            raw_counts.append(f"{label} {rows:,} 行")
    raw_hint = (
        f"（DB には {', '.join(raw_counts)} が存在しますが、現在の講座マスタの LP・募集期間に一致するレコードがありません）"
        if raw_counts
        else ""
    )
    st.warning(
        "講座マスタに紐づく**募集期間内の有効な実績データ**がまだ登録されていないため、"
        f"分析の基準日を確定できません{raw_hint}。\n\n"
        "LP パス・募集期間の設定、または取り込み対象の CSV を確認のうえ、**「データ取り込み」**画面から有効データを取り込んでください。"
    )
    if st.button("📥 データ取り込み画面へ移動する", type="primary", key="btn_missing_ref_go_import"):
        on_go_import()
        st.rerun()


def render_source_date_sync_notice(
    apps_max_date: str | None,
    ga4_max_date: str | None,
    ads_max_date: str | None,
    common_max_date: str | None,
    selected_end_date: str | None,
) -> None:
    """データ源ごとの最終日差・未着がある場合、内訳と初期終了日の自動調整理由を明示する。"""
    sources = [("申込", apps_max_date), ("GA4", ga4_max_date), ("広告", ads_max_date)]
    present = {d for _, d in sources if d}
    missing_names = [name for name, d in sources if not d]
    if not present or (len(present) <= 1 and not missing_names):
        return
    parts = [f"{name}: `{d or '未登録'}`" for name, d in sources]
    if len(present) > 1 and missing_names:
        headline = f"データ源ごとの最新日に差があり、{'・'.join(missing_names)} データが未登録です"
    elif len(present) > 1:
        headline = "データ源ごとの最新日に差があります"
    else:
        headline = f"{'・'.join(missing_names)} データが未登録です"

    align_txt = ""
    if (
        common_max_date
        and selected_end_date == common_max_date
        and apps_max_date
        and apps_max_date > common_max_date
    ):
        align_txt = (
            f" 全体 CVR・GA4 計測率の対象日を揃えるため、初期表示の終了日を共通最新日 **`{common_max_date}`** に合わせています"
            "（目標進捗一覧では申込最新日までの累計を表示しています。上の「② 集計期間を選択」から手動変更可能です）。"
        )
    st.info(f"ℹ️ **{headline}**（{' ／ '.join(parts)}）。{align_txt}")
