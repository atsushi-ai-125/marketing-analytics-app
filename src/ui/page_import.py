"""画面 3：データ取り込み・検証レポート（M-1 / M-4）。

非エンジニアが 3 ステップ以内・2 分以内で 4 種の CSV を安全に更新できる UI。
"""

from __future__ import annotations

from datetime import datetime
import json
from typing import Callable

import pandas as pd
import streamlit as st

from src.analytics.constants import (
    DATASET_COURSE_MASTER,
    DATASET_DISPLAY_ORDER,
    DATASET_LABELS,
)
from src.db.repository import load_import_logs
from src.ingestion.loader import ingest_files
from src.ingestion.master_service import CsvOverwriteDiff, detect_master_csv_overwrite_diffs
from src.ingestion.validators import detect_dataset_type, read_raw_csv
from src.ui.components import (
    clear_data_cache,
    fmt_int,
    get_active_db_path,
    load_post_import_checks_cached,
    load_sidebar_context_cached,
    render_section_header,
)

_LOG_STATUS_LABELS: dict[str, str] = {
    "success": "✅ 成功",
    "warning": "⚠️ 警告あり",
    "error": "❌ エラー",
}


def _parse_preview_date(val: object) -> str | None:
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _extract_preview_date_range(raw_df: pd.DataFrame) -> str:
    """プレビュー用に CSV 内の対象日付範囲を安全に抽出する。"""
    if "date" in raw_df.columns:
        valid = sorted(
            d for d in (_parse_preview_date(v) for v in raw_df["date"].dropna().tolist()) if d
        )
        if valid:
            return f"{valid[0]} 〜 {valid[-1]}"
    if {"recruitment_start", "recruitment_end"}.issubset(set(raw_df.columns)):
        starts = sorted(
            d for d in (_parse_preview_date(v) for v in raw_df["recruitment_start"].dropna()) if d
        )
        ends = sorted(
            d for d in (_parse_preview_date(v) for v in raw_df["recruitment_end"].dropna()) if d
        )
        if starts and ends:
            return f"{starts[0]} 〜 {ends[-1]}"
    return "—"


def render_page_import(
    on_go_master: Callable[[], None] | None = None,
    on_open_alerts: Callable[[], None] | None = None,
) -> None:
    """画面 3：データ取り込み・検証画面を描画する。"""
    st.title("📥 データ取り込み・検証")

    c_info, c_shortcut = st.columns([3.5, 1.3])
    with c_info:
        st.info(
            "**運用手順（3 ステップ）**  \n"
            "1. 下のエリアに更新したい CSV ファイル（1〜4 種類まとめて可）をドラッグ＆ドロップ  \n"
            "2. プレビューでファイル種別と対象期間を確認し、**「検証して取り込む」** ボタンをクリック（順序自動調整・日付書式自動統一・再取込でも二重計上されません）  \n"
            "3. 表示される取り込み件数と警告（欠損日など）を確認  \n"
            "※ 新しい講座の追加や目標値の変更は、左メニューの **「⚙️ 講座・目標管理」** からコード・CSV 編集なしで直接行えます（古い講座目標マスタ CSV を再取込すると画面での変更が上書きされるためご注意ください）。"
        )
    with c_shortcut:
        if on_go_master is not None:
            if st.button("⚙️ 講座・目標管理へ", width="stretch", key="import_go_master_btn"):
                on_go_master()
                st.rerun()

    db_path = get_active_db_path()
    sidebar_ctx = load_sidebar_context_cached(str(db_path))
    current_master_df: pd.DataFrame = sidebar_ctx["master"]  # type: ignore[assignment]

    # カード 1：CSV アップロード・検証取り込み
    with st.container(border=True, key="card_import_upload"):
        uploaded_files = st.file_uploader(
            "CSV ファイルを選択（4 種類まとめて選択可能）",
            type=["csv"],
            accept_multiple_files=True,
            key="csv_multi_uploader",
        )

        staged_payloads: list[tuple[str, bytes]] = []
        overwrite_warnings: list[tuple[str, list[CsvOverwriteDiff]]] = []
        if uploaded_files:
            preview_rows = []
            for uf in uploaded_files:
                raw_bytes = uf.getvalue()
                staged_payloads.append((uf.name, raw_bytes))
                try:
                    raw_df = read_raw_csv(raw_bytes)
                    detected = detect_dataset_type(list(raw_df.columns), uf.name)
                    row_cnt = f"{len(raw_df):,} 行"
                    date_rng = _extract_preview_date_range(raw_df)
                    if detected == DATASET_COURSE_MASTER and not current_master_df.empty:
                        ov_diffs = detect_master_csv_overwrite_diffs(raw_df, current_master_df)
                        if ov_diffs:
                            overwrite_warnings.append((uf.name, ov_diffs))
                except Exception:
                    detected = None
                    row_cnt = "読込エラー"
                    date_rng = "—"
                preview_rows.append(
                    {
                        "ファイル名": uf.name,
                        "自動判定された種別": DATASET_LABELS.get(detected or "", "⚠️ 判別不可"),
                        "行数": row_cnt,
                        "対象期間": date_rng,
                    }
                )
            st.caption("選択されたファイルの確認（まだデータへ反映されていません）:")
            st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

            for fname, ov_diffs in overwrite_warnings:
                sample_lines = []
                for item in ov_diffs[:5]:
                    fld_txt = ", ".join(
                        f"{d.field_label} {d.before_display} → {d.after_display}"
                        for d in item.changed_fields[:3]
                    )
                    sample_lines.append(f"- `{item.term_id}`（{item.course_name}）: {fld_txt}")
                more_txt = (
                    f"\n- …ほか {len(ov_diffs) - 5} 件" if len(ov_diffs) > 5 else ""
                )
                st.warning(
                    f"**⚠️ 上書き確認（{fname}）**: 現在の登録内容から値が上書き変更される募集回が "
                    f"**{len(ov_diffs)} 件** あります。「⚙️ 講座・目標管理」で変更した値を古い CSV で戻してしまわないかご確認ください。\n"
                    + "\n".join(sample_lines)
                    + more_txt
                )

        run_import = st.button(
            "✅ 検証して取り込む",
            type="primary",
            disabled=not bool(staged_payloads),
            help="CSV ファイルを選択すると押せるようになります。",
        )
        if run_import and staged_payloads:
            with st.spinner("CSV の検証・正規化・データ反映を実行中..."):
                report = ingest_files(staged_payloads, db_path=db_path)
                clear_data_cache()
                st.session_state["last_import_report"] = report
            # サイドバーの基準日・登録件数・最終更新を最新状態へ即座に同期する
            st.rerun()

        # 直近の実行レポート表示
        last_report = st.session_state.get("last_import_report")
        if last_report is not None:
            st.subheader("取り込み・検証レポート")
            if last_report.all_succeeded:
                st.success("選択したすべての CSV ファイルを正常に取り込み、ダッシュボードへ反映しました。")
                if on_open_alerts is not None:
                    if st.button(
                        "🔔 アラート画面で最新データを点検する",
                        key="import_open_alerts_btn",
                    ):
                        on_open_alerts()
                        st.rerun()
            else:
                st.error("一部のファイルで検証エラーが発生しました（エラーのあったファイルは取り込まれていません）。")

            for r in last_report.file_results:
                label = DATASET_LABELS.get(r.dataset_type or "", r.file_name)
                if r.success and r.stats is not None:
                    st.markdown(
                        f"- ✅ **{r.file_name}**（{label}）: "
                        f"処理 {r.stats.total_rows:,} 件（新規 {r.stats.inserted_rows:,} 件 / 上書き更新 {r.stats.updated_rows:,} 件）"
                    )
                else:
                    st.markdown(f"- ❌ **{r.file_name}**（{label}）: 取り込み中止")
                for err in r.errors:
                    st.error(f"[{r.file_name}] {err}")
                for warn in r.warnings:
                    st.warning(f"[{r.file_name}] {warn}")
                for note in r.notices:
                    st.caption(f"ℹ️ [{r.file_name}] {note}")

            if last_report.cross_checks.warnings:
                st.warning("**テーブル横断の検証警告（データ欠損・整合性）**")
                for w in last_report.cross_checks.warnings:
                    st.markdown(f"- ⚠️ {w}")
            if last_report.cross_checks.notices:
                for n in last_report.cross_checks.notices:
                    st.caption(f"ℹ️ {n}")

    # カード 2：現在のデータ登録状況・履歴
    with st.container(border=True, key="card_import_status"):
        render_section_header(
            title="現在のデータ登録状況",
            badges=[],
            note="取り込み済みの各データ種別の件数と対象期間を確認できます。",
            box_variant="actual",
        )

        data = load_sidebar_context_cached(str(db_path))
        summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
        tables_info: dict[str, dict[str, object]] = summary["tables"]  # type: ignore[assignment]

        status_rows = []
        for ds_key in DATASET_DISPLAY_ORDER:
            ds_label = DATASET_LABELS[ds_key]
            info = tables_info.get(ds_key, {})
            min_d = info.get("min_date") or "—"
            max_d = info.get("max_date") or "—"
            status_rows.append(
                {
                    "データ種別": ds_label,
                    "登録行数": fmt_int(info.get("rows", 0)),
                    "対象期間": f"{min_d} 〜 {max_d}" if min_d != "—" else "未登録",
                }
            )
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

        # 現在の DB 状態に対する横断整合性・欠損チェック結果を常設表示（キャッシュ済み）
        if summary.get("has_core_data"):
            current_checks = load_post_import_checks_cached(str(db_path))
            if current_checks.warnings:
                with st.expander(
                    f"⚠️ 現在のデータに対する整合性・欠損警告（{len(current_checks.warnings)} 件）",
                    expanded=True,
                ):
                    for w in current_checks.warnings:
                        st.markdown(f"- ⚠️ {w}")
            else:
                st.caption("✅ 現在の登録データに整合性エラー・欠損日警告はありません。")

        # 取り込み履歴（import_logs）
        logs_df = load_import_logs(db_path, limit=20)
        with st.expander(f"🕒 直近の取り込み履歴（最新 {len(logs_df)} 件）", expanded=False):
            if logs_df.empty:
                st.write("まだ取り込み履歴はありません。")
            else:
                disp_logs = pd.DataFrame(
                    {
                        "取込日時": logs_df["imported_at"],
                        "種別": logs_df["dataset_type"].map(lambda k: DATASET_LABELS.get(str(k), str(k))),
                        "ファイル名": logs_df["file_name"],
                        "処理行数": logs_df["rows_processed"].map(fmt_int),
                        "結果": logs_df["status"].map(lambda s: _LOG_STATUS_LABELS.get(str(s), str(s))),
                        "警告数": logs_df["warning_count"],
                        "警告詳細": logs_df["warnings_json"].map(
                            lambda s: " / ".join(json.loads(s)) if s and s != "[]" else "—"
                        ),
                    }
                )
                st.dataframe(disp_logs, width="stretch", hide_index=True)
