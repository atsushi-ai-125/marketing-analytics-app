"""画面 R-2：講座・目標管理（ノーコードでの新規追加・目標値変更・安全な削除・CSV 出力）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.db.repository import load_master_edit_logs
from src.ingestion.master_service import (
    TermStatusInfo,
    build_master_overview,
    export_course_master_csv_bytes,
)
from src.ui.components import (
    fmt_int,
    fmt_jpy,
    get_active_db_path,
    load_master_management_context_cached,
    render_section_header,
)
from src.ui.page_master.add_panel import _render_add_panel
from src.ui.page_master.edit_panel import _render_edit_panel
from src.ui.page_master.helpers import (
    MODE_ADD,
    MODE_EDIT,
    _LIFECYCLE_BADGE,
    _build_overview_signature,
)


def _render_master_feedback_banner(on_go_progress: Callable[[], None] | None) -> None:
    """直近の保存・登録・削除・競合結果フィードバックバナーを描画する。"""
    feedback = st.session_state.get("master_last_feedback")
    if not isinstance(feedback, dict):
        return
    fb_level = str(feedback.get("level", "success"))
    fb_msg = str(feedback.get("message", ""))
    c_msg, c_act = st.columns([4, 1])
    with c_msg:
        if fb_level == "warning":
            st.warning(f"⚠️ {fb_msg}")
        else:
            st.success(f"✅ {fb_msg}")
    with c_act:
        if on_go_progress is not None and fb_level == "success":
            if st.button("📊 目標進捗一覧で確認", width="stretch", key="master_go_progress_btn"):
                st.session_state.pop("master_last_feedback", None)
                on_go_progress()
                st.rerun()


def _build_overview_display_df(
    overview_df: pd.DataFrame,
    status_map: dict[str, TermStatusInfo],
) -> pd.DataFrame:
    """登録済み一覧テーブル表示用の DataFrame を整形する。"""
    def _short_actual(tid: str) -> str:
        info = status_map[tid]
        if info.has_apps_or_ads:
            return "あり"
        if info.has_ga4_in_period:
            return "GA4のみ"
        return "未登録"

    return pd.DataFrame(
        {
            "状態": overview_df["lifecycle_status"].map(
                lambda s: _LIFECYCLE_BADGE.get(str(s), str(s))
            ),
            "講座名": overview_df["course_name"],
            "募集回ID": overview_df["term_id"],
            "募集回名称": overview_df["term_name"],
            "募集期間": overview_df["recruitment_start"].astype(str)
            + " 〜 "
            + overview_df["recruitment_end"].astype(str),
            "開講日": overview_df["course_start"],
            "目標": overview_df["target_applications"].map(fmt_int),
            "広告予算": overview_df["ad_budget_jpy"].map(fmt_jpy),
            "LPパス": overview_df["landing_page"],
            "実績": overview_df["term_id"].astype(str).map(_short_actual),
        }
    )


def _render_master_overview_card(
    master_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    status_map: dict[str, TermStatusInfo],
    form_rev: int,
) -> None:
    """カード 1：登録済みの講座・募集回一覧テーブルおよび最新マスタ CSV ダウンロードを描画する。"""
    with st.container(border=True, key="card_master_overview"):
        c_head, c_dl = st.columns([3.2, 1.1])
        with c_head:
            render_section_header(
                title=f"登録済みの講座・募集回一覧（全 {len(overview_df)} 件）",
                badges=[],
                note="募集中 → 募集前 → 終了の順に表示しています。行をクリックすると下の編集フォームにそのまま読み込まれます。",
                box_variant="actual",
            )
        with c_dl:
            csv_bytes = export_course_master_csv_bytes(master_df)
            st.download_button(
                label="📥 マスタ CSV 出力",
                data=csv_bytes,
                file_name="course_master.csv",
                mime="text/csv",
                width="stretch",
                disabled=master_df.empty,
                help="画面で編集した最新の講座マスタを、そのまま再取込可能な UTF-8 CSV としてダウンロードします。",
                key="master_export_csv_btn",
            )

        if overview_df.empty:
            st.info("まだ講座・募集回が登録されていません。下のフォームから新規登録するか、CSV を取り込んでください。")
            return

        disp_df = _build_overview_display_df(overview_df, status_map)
        overview_sig = _build_overview_signature(overview_df)
        selection_event = st.dataframe(
            disp_df,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"master_overview_table_{form_rev}_{overview_sig}",
        )
        selected_rows = (
            selection_event.selection.rows
            if selection_event is not None and hasattr(selection_event, "selection")
            else []
        )
        if selected_rows:
            sel_idx = int(selected_rows[0])
            if 0 <= sel_idx < len(overview_df):
                clicked_tid = str(overview_df.iloc[sel_idx]["term_id"])
                if st.session_state.get("_master_last_table_clicked_tid") != clicked_tid:
                    st.session_state["_master_last_table_clicked_tid"] = clicked_tid
                    st.session_state["pending_master_edit_term"] = clicked_tid
                    st.session_state["pending_master_mode"] = MODE_EDIT
        else:
            st.session_state["_master_last_table_clicked_tid"] = None


@st.fragment
def _render_operation_card(
    db_path: Path,
    master_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    status_map: dict[str, TermStatusInfo],
    reference_date: str | None,
    form_rev: int,
) -> None:
    """カード 2：操作エリア（@st.fragment で入力中の差分・金額・検証を高速リアルタイム更新）。"""
    with st.container(border=True, key="card_master_operations"):
        if "pending_master_mode" in st.session_state:
            st.session_state["master_mode_radio"] = st.session_state.pop("pending_master_mode")
        if "pending_master_edit_term" in st.session_state:
            pending_tid = st.session_state.pop("pending_master_edit_term")
            if pending_tid == "__RESET__":
                st.session_state.pop("master_edit_term_select", None)
            else:
                st.session_state["master_edit_term_select"] = pending_tid

        if "master_mode_radio" not in st.session_state:
            st.session_state["master_mode_radio"] = MODE_EDIT if not overview_df.empty else MODE_ADD

        mode = st.radio(
            "操作を選択",
            options=[MODE_EDIT, MODE_ADD],
            horizontal=True,
            key="master_mode_radio",
            label_visibility="collapsed",
        )
        st.markdown(
            "<hr style='margin:4px 0 12px 0;border:none;border-top:1px solid #e2e8f0;'>",
            unsafe_allow_html=True,
        )
        if mode == MODE_EDIT:
            _render_edit_panel(
                db_path=db_path,
                master_df=master_df,
                overview_df=overview_df,
                status_map=status_map,
                form_rev=form_rev,
            )
        else:
            _render_add_panel(
                db_path=db_path,
                master_df=master_df,
                reference_date=reference_date,
                form_rev=form_rev,
            )


def _render_master_history_expander(db_path: Path) -> None:
    """カード 3：マスタ変更履歴（折りたたみ・既存 import_logs の master_edit 行を表示）。"""
    logs_df = load_master_edit_logs(db_path, limit=30)
    with st.expander(f"🕒 講座・目標の変更履歴（最新 {len(logs_df)} 件）", expanded=False):
        if logs_df.empty:
            st.caption("まだこの画面からの変更履歴はありません。")
        else:
            disp_logs = pd.DataFrame(
                {
                    "操作日時": logs_df["imported_at"],
                    "操作・対象": logs_df["file_name"],
                    "反映行数": logs_df["rows_processed"].map(fmt_int),
                    "変更内容": logs_df["warnings_json"].map(
                        lambda s: " / ".join(json.loads(s)) if s and s != "[]" else "—"
                    ),
                }
            )
            st.dataframe(disp_logs, width="stretch", hide_index=True)


def render_page_master(
    on_go_progress: Callable[[], None] | None = None,
) -> None:
    """画面 R-2：講座・目標管理画面を描画する。"""
    just_entered = st.session_state.get("last_rendered_page") != "master"
    st.session_state["last_rendered_page"] = "master"
    if just_entered:
        st.session_state.pop("master_last_feedback", None)

    st.title("⚙️ 講座・目標管理")
    st.caption(
        "コードや CSV ファイルを直接編集せずに、新しい講座・募集回の登録や目標申込数・広告予算・期間の変更ができます。"
        "保存内容はすべての分析画面へ即座に反映されます。"
    )

    db_path = get_active_db_path()
    ctx = load_master_management_context_cached(str(db_path))
    master_df: pd.DataFrame = ctx["master"]  # type: ignore[assignment]
    actuals: dict[str, dict[str, object]] = ctx["actuals"]  # type: ignore[assignment]
    summary: dict[str, object] = ctx["summary"]  # type: ignore[assignment]
    reference_date: str | None = summary.get("reference_date")  # type: ignore[assignment]

    overview_df, status_map = build_master_overview(master_df, actuals, reference_date)
    form_rev = int(st.session_state.get("master_form_rev", 0))

    _render_master_feedback_banner(on_go_progress)
    _render_master_overview_card(master_df, overview_df, status_map, form_rev)
    _render_operation_card(db_path, master_df, overview_df, status_map, reference_date, form_rev)
    _render_master_history_expander(db_path)
