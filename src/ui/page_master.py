"""画面 R-2：講座・目標管理（ノーコードでの新規追加・目標値変更・安全な削除・CSV 出力）。

非エンジニアの運用担当者がコードや CSV を直接触らずに、
安全かつ迷わず講座・募集回マスタを運用できる画面。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from src.db.repository import load_master_edit_logs
from src.ingestion.master_service import (
    FieldDiff,
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_UPCOMING,
    TermStatusInfo,
    build_master_overview,
    create_course_term,
    delete_course_term,
    export_course_master_csv_bytes,
    suggest_next_course_id,
    suggest_next_term_defaults,
    update_course_term,
    validate_edit_term_input,
    validate_new_term_input,
)
from src.ui.components import (
    clear_data_cache,
    clear_shared_term_state,
    fmt_int,
    fmt_jpy,
    get_active_db_path,
    load_master_management_context_cached,
    render_section_header,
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


def _render_edit_panel(
    db_path: Path,
    master_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    status_map: dict[str, TermStatusInfo],
    form_rev: int,
) -> None:
    """既存募集回の編集・削除パネルを描画する。"""
    if overview_df.empty:
        st.info("まだ講座・募集回が登録されていません。「➕ 新しい講座・募集回を追加」から登録してください。")
        return

    term_options = overview_df["term_id"].astype(str).tolist()
    label_map = {
        str(r.term_id): (
            f"{_LIFECYCLE_BADGE.get(str(r.lifecycle_status), str(r.lifecycle_status))} "
            f"{r.course_name} / {r.term_name}（{r.term_id}）"
        )
        for r in overview_df.itertuples(index=False)
    }

    if (
        "master_edit_term_select" not in st.session_state
        or st.session_state["master_edit_term_select"] not in term_options
    ):
        st.session_state["master_edit_term_select"] = term_options[0]

    selected_tid = st.selectbox(
        "編集する募集回を選択（上の一覧テーブルの行クリックでも切り替えられます）",
        options=term_options,
        format_func=lambda tid: label_map.get(tid, tid),
        key="master_edit_term_select",
    )

    orig_row = master_df[master_df["term_id"] == selected_tid].iloc[0].to_dict()
    status_info = status_map[selected_tid]

    # フォーム表示時点の行スナップショットを保持（別セッション・CSV 取込による先行変更の検知用）
    snapshot_key = f"_edit_snapshot_{selected_tid}_{form_rev}"
    if snapshot_key not in st.session_state:
        st.session_state[snapshot_key] = dict(orig_row)
    expected_original: dict[str, object] = st.session_state[snapshot_key]

    # 選択回の状態サマリー（1 行）
    badge = _LIFECYCLE_BADGE.get(status_info.lifecycle_status, status_info.lifecycle_status)
    actual_txt = (
        f"申込 {status_info.apps_days} 日分（計 {status_info.total_applications:,} 件） / "
        f"広告 {status_info.ads_days} 日分 / 期間内 GA4 {status_info.ga4_days} 日分"
    )
    st.caption(
        f"対象: **{orig_row['course_name']}**（`{selected_tid}` / `{orig_row['landing_page']}`） ｜ "
        f"状態: **{badge}** ｜ 紐づくデータ: {actual_txt}"
    )

    # 終了済み回の初期ロック制御
    unlock_completed = False
    is_locked_all = False
    if status_info.is_completed:
        st.warning(
            "この募集回は **募集終了済み** です。目標申込数や募集期間を変更すると、"
            "他講座の進捗判定に使う基準カーブ S(p) や前回募集比較（R-3）の結果に影響します。"
        )
        unlock_completed = st.checkbox(
            "終了済みの募集回を編集する（他講座の判定・比較へ影響する可能性を理解してロック解除）",
            value=False,
            key=f"unlock_completed_{selected_tid}_{form_rev}",
        )
        is_locked_all = not unlock_completed

    lock_key_fields = is_locked_all or status_info.lock_course_and_lp
    if not is_locked_all and status_info.lock_course_and_lp:
        st.caption(
            "🔒 実績データ（申込・広告・GA4）との紐づけを保護するため、`募集回ID`・`講座ID`・`LPパス` は固定されています。"
        )

    kp = f"edit_{selected_tid}_{form_rev}"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input(
            "募集回ID",
            value=str(orig_row["term_id"]),
            disabled=True,
            help="主キーのため変更できません。",
            key=f"{kp}_term_id",
        )
    with c2:
        new_course_id = st.text_input(
            "講座ID",
            value=str(orig_row["course_id"]),
            disabled=lock_key_fields,
            help="実績データがある回または終了済み回では変更できません。",
            key=f"{kp}_course_id",
        )
    with c3:
        new_landing_page = st.text_input(
            "LPパス",
            value=str(orig_row["landing_page"]),
            disabled=lock_key_fields,
            help="例: /course-a/（GA4 の landingPage と一致させてください）",
            key=f"{kp}_landing_page",
        )

    c4, c5 = st.columns(2)
    with c4:
        new_course_name = st.text_input(
            "講座名",
            value=str(orig_row["course_name"]),
            disabled=is_locked_all,
            help="講座名を変更すると、同じ講座IDのすべての募集回へ自動的に同期されます。",
            key=f"{kp}_course_name",
        )
    with c5:
        new_term_name = st.text_input(
            "募集回名称",
            value=str(orig_row["term_name"]),
            disabled=is_locked_all,
            help="例: 2026 Autumn",
            key=f"{kp}_term_name",
        )

    d1, d2, d3 = st.columns(3)
    with d1:
        new_rec_start = st.date_input(
            "募集開始日",
            value=_to_date(str(orig_row["recruitment_start"])),
            disabled=is_locked_all,
            key=f"{kp}_rec_start",
        )
    with d2:
        new_rec_end = st.date_input(
            "募集終了日（当日含む）",
            value=_to_date(str(orig_row["recruitment_end"])),
            disabled=is_locked_all,
            key=f"{kp}_rec_end",
        )
    with d3:
        new_course_start = st.date_input(
            "開講日",
            value=_to_date(str(orig_row["course_start"])),
            disabled=is_locked_all,
            key=f"{kp}_course_start",
        )

    n1, n2 = st.columns(2)
    with n1:
        new_target_apps = int(
            st.number_input(
                "目標申込数（件）",
                min_value=1,
                step=100,
                value=int(orig_row["target_applications"]),
                disabled=is_locked_all,
                key=f"{kp}_target_apps",
            )
        )
        st.caption(f"入力中: **{new_target_apps:,} 件**")
    with n2:
        new_ad_budget = int(
            st.number_input(
                "広告予算（円）",
                min_value=0,
                step=100000,
                value=int(orig_row["ad_budget_jpy"]),
                disabled=is_locked_all,
                key=f"{kp}_ad_budget",
            )
        )
        st.caption(_format_budget_hint(new_target_apps, new_ad_budget))

    updated_record: dict[str, object] = {
        "term_id": str(orig_row["term_id"]),
        "course_id": new_course_id,
        "course_name": new_course_name,
        "landing_page": new_landing_page,
        "term_name": new_term_name,
        "recruitment_start": _format_date_input(new_rec_start),
        "recruitment_end": _format_date_input(new_rec_end),
        "course_start": _format_date_input(new_course_start),
        "target_applications": new_target_apps,
        "ad_budget_jpy": new_ad_budget,
    }

    # リアルタイム検証・Before→After 差分表示
    if not is_locked_all:
        outcome = validate_edit_term_input(
            original_row=orig_row,
            updated_record=updated_record,
            existing_master_df=master_df,
            status_info=status_info,
            unlock_completed=unlock_completed,
        )

        st.divider()
        if outcome.errors:
            for err in outcome.errors:
                st.error(f"❌ {err}")
        elif not outcome.diffs:
            st.caption("変更したい項目を編集すると、ここに変更前後の差分が表示されます。")
        else:
            st.markdown("**変更内容の確認（保存前プレビュー）**")
            diff_df = pd.DataFrame(
                [
                    {
                        "変更項目": d.field_label,
                        "変更前": d.before_display,
                        "変更後": d.after_display,
                    }
                    for d in outcome.diffs
                ]
            )
            st.dataframe(diff_df, width="stretch", hide_index=True)

            if outcome.sync_course_name_count > 0:
                st.info(
                    f"ℹ️ 講座名を変更するため、同じ講座（{orig_row['course_id']}）の他 "
                    f"**{outcome.sync_course_name_count} 件** の募集回にも新しい講座名が自動反映されます。"
                )

        warning_ack = True
        if outcome.warnings:
            for w in outcome.warnings:
                st.warning(f"⚠️ {w}")
            if outcome.requires_warning_ack:
                ack_sig = _build_warning_ack_signature(outcome.diffs, outcome.warnings)
                warning_ack = st.checkbox(
                    "上記の警告・影響範囲を確認したうえで保存する",
                    value=False,
                    key=f"{kp}_warn_ack_{ack_sig}",
                )

        can_save = (
            outcome.is_valid
            and bool(outcome.diffs)
            and (not outcome.requires_warning_ack or warning_ack)
        )
        if st.button(
            "💾 変更を保存する",
            type="primary",
            disabled=not can_save,
            key=f"{kp}_save_btn",
        ):
            res = update_course_term(
                term_id=selected_tid,
                updated_record=updated_record,
                unlock_completed=unlock_completed,
                warning_acknowledged=warning_ack,
                expected_original=expected_original,
                expected_warnings=outcome.warnings,
                db_path=db_path,
            )
            if res.success:
                clear_data_cache()
                # 期間・LP・講座の変更時のみ対象募集回のフィルタ状態をクリアし、目標値や名称のみの変更時は保持する
                filter_affecting_fields = {"course_id", "landing_page", "recruitment_start", "recruitment_end"}
                if any(str(orig_row[f]) != str(updated_record[f]) for f in filter_affecting_fields):
                    clear_shared_term_state(selected_tid)
                st.session_state.pop(snapshot_key, None)
                st.session_state["master_form_rev"] = form_rev + 1
                st.session_state["master_last_feedback"] = {
                    "level": "success",
                    "message": res.message,
                    "term_id": selected_tid,
                }
                st.rerun(scope="app")
            else:
                if res.conflict:
                    clear_data_cache()
                    st.session_state.pop(snapshot_key, None)
                    st.session_state["master_form_rev"] = form_rev + 1
                    st.session_state["master_last_feedback"] = {
                        "level": "warning",
                        "message": res.message,
                        "term_id": selected_tid,
                    }
                    st.rerun(scope="app")
                for err in res.errors:
                    st.error(err)

    # 削除セクション（折りたたみ）
    with st.expander("🗑️ この募集回を削除する（誤登録の取り消し用）", expanded=False):
        if not status_info.can_delete:
            st.info(f"🔒 {status_info.delete_block_reason}")
        else:
            st.warning(
                f"募集回 **{selected_tid}（{orig_row['course_name']} / {orig_row['term_name']}）** をマスタから削除します。"
                "この操作は元に戻せません。"
            )
            if status_info.has_ga4_in_period:
                st.caption(
                    f"※ 対象 LP の募集期間内に GA4 流入データ（{status_info.ga4_days} 日分）が存在します。"
                    "マスタを削除しても GA4 データ自体は消えませんが、募集回としての集計対象から外れます。"
                )
            confirm_del = st.checkbox(
                f"「{selected_tid}」を削除することを確認しました",
                value=False,
                key=f"{kp}_confirm_delete",
            )
            if st.button(
                "🗑️ 削除を実行する",
                disabled=not confirm_del,
                key=f"{kp}_delete_btn",
            ):
                del_res = delete_course_term(selected_tid, db_path=db_path)
                if del_res.success:
                    clear_data_cache()
                    clear_shared_term_state(selected_tid)
                    st.session_state["master_form_rev"] = form_rev + 1
                    st.session_state["pending_master_edit_term"] = "__RESET__"
                    st.session_state["master_last_feedback"] = {
                        "level": "success",
                        "message": del_res.message,
                        "term_id": None,
                    }
                    st.rerun(scope="app")
                else:
                    for err in del_res.errors:
                        st.error(err)


def _render_add_panel(
    db_path: Path,
    master_df: pd.DataFrame,
    reference_date: str | None,
    form_rev: int,
) -> None:
    """新規講座・新規募集回の登録パネルを描画する。"""
    has_existing_courses = not master_df.empty
    if has_existing_courses:
        add_submode = st.radio(
            "登録パターンを選択",
            options=[ADD_SUBMODE_EXISTING, ADD_SUBMODE_NEW],
            horizontal=True,
            key="master_add_submode_radio",
        )
    else:
        add_submode = ADD_SUBMODE_NEW
        st.caption("現在はマスタが空のため、最初の講座を新規登録します。")

    if add_submode == ADD_SUBMODE_EXISTING and has_existing_courses:
        course_rows = (
            master_df.sort_values(by=["course_id", "recruitment_end"], ascending=[True, False])
            .drop_duplicates(subset=["course_id"], keep="first")
            .reset_index(drop=True)
        )
        course_ids = course_rows["course_id"].astype(str).tolist()
        course_labels = {
            str(r.course_id): f"{r.course_name}（{r.course_id} / {r.landing_page}）"
            for r in course_rows.itertuples(index=False)
        }
        chosen_cid = st.selectbox(
            "対象講座を選択（講座ID・講座名・LPパスを自動で引き継ぎます）",
            options=course_ids,
            format_func=lambda cid: course_labels.get(cid, cid),
            key="master_add_existing_course_select",
        )
        suggestion = suggest_next_term_defaults(master_df, chosen_cid)
        assert suggestion is not None

        st.info(
            f"前回募集回 **{suggestion.source_term_id}** の設定をもとに、募集回ID・期間・目標値の初期候補を入力済みです。"
            "必要に応じて調整してください。"
        )
        kp = f"add_ex_{chosen_cid}_{form_rev}"

        c1, c2, c3 = st.columns(3)
        with c1:
            st.text_input(
                "講座ID（自動引き継ぎ）",
                value=suggestion.course_id,
                disabled=True,
                key=f"{kp}_course_id",
            )
        with c2:
            st.text_input(
                "講座名（自動引き継ぎ）",
                value=suggestion.course_name,
                disabled=True,
                key=f"{kp}_course_name",
            )
        with c3:
            st.text_input(
                "LPパス（自動引き継ぎ）",
                value=suggestion.landing_page,
                disabled=True,
                key=f"{kp}_landing_page",
            )

        c4, c5 = st.columns(2)
        with c4:
            in_term_id = st.text_input(
                "新しい募集回ID",
                value=suggestion.suggested_term_id,
                help="広告・申込 CSV の term_id と完全一致させてください（例: A-2027S）。",
                key=f"{kp}_term_id",
            )
        with c5:
            in_term_name = st.text_input(
                "募集回名称",
                value=suggestion.suggested_term_name,
                help="例: 2027 Spring",
                key=f"{kp}_term_name",
            )

        d1, d2, d3 = st.columns(3)
        with d1:
            in_rec_start = st.date_input(
                "募集開始日",
                value=suggestion.suggested_recruitment_start,
                key=f"{kp}_rec_start",
            )
        with d2:
            in_rec_end = st.date_input(
                "募集終了日（当日含む）",
                value=suggestion.suggested_recruitment_end,
                key=f"{kp}_rec_end",
            )
        with d3:
            in_course_start = st.date_input(
                "開講日",
                value=suggestion.suggested_course_start,
                key=f"{kp}_course_start",
            )

        n1, n2 = st.columns(2)
        with n1:
            in_target_apps = int(
                st.number_input(
                    "目標申込数（件）",
                    min_value=1,
                    step=100,
                    value=suggestion.suggested_target_applications,
                    key=f"{kp}_target_apps",
                )
            )
            st.caption(f"入力中: **{in_target_apps:,} 件**")
        with n2:
            in_ad_budget = int(
                st.number_input(
                    "広告予算（円）",
                    min_value=0,
                    step=100000,
                    value=suggestion.suggested_ad_budget_jpy,
                    key=f"{kp}_ad_budget",
                )
            )
            st.caption(_format_budget_hint(in_target_apps, in_ad_budget))

        record = {
            "course_id": suggestion.course_id,
            "course_name": suggestion.course_name,
            "landing_page": suggestion.landing_page,
            "term_id": in_term_id,
            "term_name": in_term_name,
            "recruitment_start": _format_date_input(in_rec_start),
            "recruitment_end": _format_date_input(in_rec_end),
            "course_start": _format_date_input(in_course_start),
            "target_applications": in_target_apps,
            "ad_budget_jpy": in_ad_budget,
        }
        mode_key = "existing_course"
    else:
        suggested_cid = suggest_next_course_id(master_df)
        base_dt = _to_date(reference_date) if reference_date else date.today()
        default_start = base_dt + timedelta(days=1)
        default_end = default_start + timedelta(days=60)
        default_course_start = default_end + timedelta(days=20)
        kp = f"add_new_{form_rev}"

        c1, c2, c3 = st.columns(3)
        with c1:
            in_course_id = st.text_input(
                "新しい講座ID",
                value=suggested_cid,
                help="例: C006（既存講座と重複しない ID）",
                key=f"{kp}_course_id",
            )
        with c2:
            in_course_name = st.text_input(
                "講座名",
                value="",
                placeholder="例: 講座F",
                key=f"{kp}_course_name",
            )
        with c3:
            in_landing_page = st.text_input(
                "LPパス",
                value="",
                placeholder="例: /course-f/",
                help="前後スラッシュ付きパス形式。GA4 の landingPage と一致させてください。",
                key=f"{kp}_landing_page",
            )

        c4, c5 = st.columns(2)
        with c4:
            in_term_id = st.text_input(
                "募集回ID",
                value="",
                placeholder="例: F-2027S",
                help="広告・申込 CSV の term_id と完全一致させてください。",
                key=f"{kp}_term_id",
            )
        with c5:
            in_term_name = st.text_input(
                "募集回名称",
                value="",
                placeholder="例: 2027 Spring",
                key=f"{kp}_term_name",
            )

        d1, d2, d3 = st.columns(3)
        with d1:
            in_rec_start = st.date_input(
                "募集開始日",
                value=default_start,
                key=f"{kp}_rec_start",
            )
        with d2:
            in_rec_end = st.date_input(
                "募集終了日（当日含む）",
                value=default_end,
                key=f"{kp}_rec_end",
            )
        with d3:
            in_course_start = st.date_input(
                "開講日",
                value=default_course_start,
                key=f"{kp}_course_start",
            )

        n1, n2 = st.columns(2)
        with n1:
            in_target_apps = int(
                st.number_input(
                    "目標申込数（件）",
                    min_value=1,
                    step=100,
                    value=5000,
                    key=f"{kp}_target_apps",
                )
            )
            st.caption(f"入力中: **{in_target_apps:,} 件**")
        with n2:
            in_ad_budget = int(
                st.number_input(
                    "広告予算（円）",
                    min_value=0,
                    step=100000,
                    value=3000000,
                    key=f"{kp}_ad_budget",
                )
            )
            st.caption(_format_budget_hint(in_target_apps, in_ad_budget))

        record = {
            "course_id": in_course_id,
            "course_name": in_course_name,
            "landing_page": in_landing_page,
            "term_id": in_term_id,
            "term_name": in_term_name,
            "recruitment_start": _format_date_input(in_rec_start),
            "recruitment_end": _format_date_input(in_rec_end),
            "course_start": _format_date_input(in_course_start),
            "target_applications": in_target_apps,
            "ad_budget_jpy": in_ad_budget,
        }
        mode_key = "new_course"

    outcome = validate_new_term_input(record, master_df, mode=mode_key)
    st.divider()
    if outcome.errors:
        for err in outcome.errors:
            st.error(f"❌ {err}")
    elif outcome.normalized_record is not None:
        nr = outcome.normalized_record
        st.success(
            f"✅ 登録可能：**{nr['course_name']} / {nr['term_name']}（{nr['term_id']}）** ｜ "
            f"LP: `{nr['landing_page']}` ｜ 期間: `{nr['recruitment_start']} 〜 {nr['recruitment_end']}` ｜ "
            f"目標: **{int(nr['target_applications']):,} 件** ｜ 予算: **¥{int(nr['ad_budget_jpy']):,}**"
        )

    if st.button(
        "✅ この内容で登録する",
        type="primary",
        disabled=not outcome.is_valid,
        key=f"{kp}_create_btn",
    ):
        res = create_course_term(record, mode=mode_key, db_path=db_path)
        if res.success:
            clear_data_cache()
            st.session_state["master_form_rev"] = form_rev + 1
            st.session_state["pending_master_edit_term"] = res.term_id
            st.session_state["pending_master_mode"] = MODE_EDIT
            st.session_state["master_last_feedback"] = {
                "level": "success",
                "message": res.message,
                "term_id": res.term_id,
            }
            st.rerun(scope="app")
        else:
            for err in res.errors:
                st.error(err)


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

    # 直近の保存・登録・削除・競合結果フィードバック（他画面へ遷移して戻ると自動クリア）
    feedback = st.session_state.get("master_last_feedback")
    if isinstance(feedback, dict):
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

    # カード 1：登録済みの講座・募集回一覧＋最新マスタ CSV ダウンロード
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
        else:
            def _short_actual(tid: str) -> str:
                info = status_map[tid]
                if info.has_apps_or_ads:
                    return "あり"
                if info.has_ga4_in_period:
                    return "GA4のみ"
                return "未登録"

            disp_df = pd.DataFrame(
                {
                    "状態": overview_df["lifecycle_status"].map(
                        lambda s: _LIFECYCLE_BADGE.get(str(s), str(s))
                    ),
                    "講座名": overview_df["course_name"],
                    "募集回ID": overview_df["term_id"],
                    "募集回名称": overview_df["term_name"],
                    "募集開始": overview_df["recruitment_start"],
                    "募集終了": overview_df["recruitment_end"],
                    "開講日": overview_df["course_start"],
                    "目標": overview_df["target_applications"].map(fmt_int),
                    "広告予算": overview_df["ad_budget_jpy"].map(fmt_jpy),
                    "LPパス": overview_df["landing_page"],
                    "実績": overview_df["term_id"].astype(str).map(_short_actual),
                }
            )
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

    # カード 2：操作エリア（@st.fragment で入力中の差分・金額・検証を高速リアルタイム更新）
    @st.fragment
    def _render_operation_card() -> None:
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
                st.session_state["master_mode_radio"] = (
                    MODE_EDIT if not overview_df.empty else MODE_ADD
                )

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

    _render_operation_card()

    # カード 3：マスタ変更履歴（折りたたみ・既存 import_logs の master_edit 行を表示）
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
