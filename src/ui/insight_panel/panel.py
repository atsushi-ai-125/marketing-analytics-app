"""O-2 インサイト要約パネル（トップ画面 M-3 最上部へのコンパクト埋め込み UI）。

docs/ui_ux_guidelines.md（セマンティックカラー・結論ファースト・文字切れ防止）に準拠し、
初回表示は 4〜5 行のコンパクト構成＋1 クリック深掘り遷移・展開根拠表・詳細ポップオーバーで構成する。
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from src.insights import (
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    generate_and_save_insight,
)
from src.ui.components.formatters import fmt_status_badge
from src.ui.components.styles import render_conclusion_banner
from src.ui.insight_panel.data import (
    InsightDisplayData,
    resolve_insight_display_data,
)
from src.ui.insight_panel.details import (
    format_verification_status_line,
    render_fact_evidence_expander,
    render_generation_details_popover,
)

NavigateInsightCallback = Callable[
    [str, str | None, str | None, str | None, list[str] | None],
    None,
]

_SEVERITY_ICONS: dict[str, str] = {
    "danger": "🔴",
    "warning": "🟡",
    "ok": "🟢",
    "info": "⬜",
}
_CLAIM_KIND_BADGES: dict[str, str] = {
    "diagnosis": "診断",
    "hypothesis": "仮説・確認",
    "fact": "事実",
}
_MAX_VISIBLE_POINTS = 2


def _render_compact_bullet(prefix_label: str, summary_text: str, evidence_texts: list[str]) -> None:
    """1 項目（要約＋先頭根拠）を控えめなスレート色で簡潔に描画する。"""
    safe_prefix = html.escape(prefix_label)
    safe_summary = html.escape(summary_text)
    ev_html = ""
    if evidence_texts:
        ev_joined = " ／ ".join(evidence_texts[:2])
        if len(evidence_texts) > 2:
            ev_joined += f"（他{len(evidence_texts) - 2}件）"
        ev_html = (
            f'<div style="font-size:0.80rem;color:#475569;margin-top:2px;line-height:1.4;">'
            f"根拠：{html.escape(ev_joined)}</div>"
        )
    st.markdown(
        f'<div style="padding:5px 8px;margin-bottom:6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;">'
        f'<div style="font-size:0.86rem;color:#0f172a;line-height:1.45;">'
        f'<span style="display:inline-block;font-size:0.72rem;font-weight:600;color:#334155;'
        f'background:#ffffff;border:1px solid #cbd5e1;border-radius:999px;padding:0px 7px;margin-right:6px;">'
        f"{safe_prefix}</span>{safe_summary}</div>{ev_html}</div>",
        unsafe_allow_html=True,
    )


def _render_key_points(rendered: dict[str, Any]) -> None:
    """要因候補と注力チャネルを 2 列コンパクト構成で描画する。"""
    factors: list[dict[str, Any]] = list(rendered.get("factor_candidates") or [])
    channels: list[dict[str, Any]] = list(rendered.get("channel_highlights") or [])

    col_f, col_c = st.columns(2)
    with col_f:
        st.markdown("**要因・確認ポイント**")
        for item in factors[:_MAX_VISIBLE_POINTS]:
            kind_lbl = _CLAIM_KIND_BADGES.get(str(item.get("kind") or ""), "要点")
            _render_compact_bullet(
                kind_lbl,
                str(item.get("template_text") or ""),
                list(item.get("evidence_texts") or []),
            )
        if len(factors) > _MAX_VISIBLE_POINTS:
            st.caption(f"※ 他 {len(factors) - _MAX_VISIBLE_POINTS} 件の要因は下の「要約の根拠・参照数値一覧」内で確認できます。")

    with col_c:
        st.markdown("**注力チャネル・直近変化**")
        for item in channels[:_MAX_VISIBLE_POINTS]:
            _render_compact_bullet(
                "チャネル",
                str(item.get("template_text") or ""),
                list(item.get("evidence_texts") or []),
            )
        if len(channels) > _MAX_VISIBLE_POINTS:
            st.caption(f"※ 他 {len(channels) - _MAX_VISIBLE_POINTS} 件のチャネル変化は下の「要約の根拠・参照数値一覧」内で確認できます。")


def _render_action_buttons(
    actions: list[dict[str, Any]],
    scope_key: str,
    on_navigate_insight: NavigateInsightCallback | None,
) -> None:
    """推奨深掘り遷移ボタン（最大 2 件）を描画し、期間・チャネル引継ぎ遷移を実行する。"""
    if not actions or on_navigate_insight is None:
        return
    cols = st.columns(len(actions))
    for idx, act in enumerate(actions[:2]):
        label = str(act.get("label") or "詳細を確認 →")
        tid = act.get("term_id")
        start_d = act.get("start_date")
        end_d = act.get("end_date")
        chs = [str(c) for c in (act.get("channels") or []) if c]
        page_key = str(act.get("page_key") or "dashboard")
        reason = str(act.get("reason_template") or "")
        with cols[idx]:
            if st.button(
                label,
                key=f"insight_nav_{scope_key}_{idx}_{act.get('transition_id')}",
                type="primary" if idx == 0 else "secondary",
                width="stretch",
                help=reason or None,
            ):
                on_navigate_insight(
                    page_key,
                    str(tid) if tid else None,
                    str(start_d) if start_d else None,
                    str(end_d) if end_d else None,
                    chs,
                )
                st.rerun()


def render_insight_panel(
    *,
    db_path: Path | str,
    ref_date: str,
    progress_df: pd.DataFrame,
    on_navigate_insight: NavigateInsightCallback | None = None,
) -> None:
    """トップ画面（M-3）最上部にコンパクトなインサイト要約カードを描画する。"""
    with st.container(border=True, key="card_insight_summary"):
        c_title, c_scope, c_refresh = st.columns([2.7, 2.1, 1.1])
        with c_title:
            st.markdown(
                f'<div style="display:flex;align-items:baseline;flex-wrap:wrap;gap:6px;font-size:1.06rem;font-weight:700;color:#0f172a;padding-top:2px;">'
                f'<span style="white-space:nowrap;">🧭 本日のインサイト要約</span>'
                f'<span style="display:inline-block;white-space:nowrap;font-size:0.78rem;font-weight:500;color:#64748b;">基準日 {html.escape(ref_date)}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_scope:
            scope_choice = st.radio(
                "要約スコープ",
                options=["全体ブリーフィング", "講座別インサイト"],
                horizontal=True,
                key="insight_scope_mode",
                label_visibility="collapsed",
            )

        scope_type = SCOPE_OVERALL
        scope_key = OVERALL_SCOPE_KEY
        if scope_choice == "講座別インサイト" and not progress_df.empty:
            scope_type = SCOPE_TERM
            term_ids = [str(r.term_id) for r in progress_df.itertuples(index=False)]
            term_labels = {
                str(r.term_id): f"{r.course_name} ({r.term_id}) [{fmt_status_badge(str(r.status))}]"
                for r in progress_df.itertuples(index=False)
            }
            default_tid = str(st.session_state.get("selected_term_id") or term_ids[0])
            if default_tid not in term_ids:
                default_tid = term_ids[0]
            if st.session_state.get("insight_term_select") not in term_ids:
                st.session_state["insight_term_select"] = default_tid
            scope_key = str(
                st.selectbox(
                    "要約を表示する講座・募集回（完了済み含む）",
                    options=term_ids,
                    format_func=lambda tid: term_labels.get(str(tid), str(tid)),
                    key="insight_term_select",
                )
            )

        data: InsightDisplayData = resolve_insight_display_data(
            db_path,
            scope_type=scope_type,
            scope_key=scope_key,
            reference_date=ref_date,
        )

        with c_refresh:
            btn_label = "💾 要約を保存" if data.is_unsaved_preview else "🔄 要約を更新"
            if st.button(btn_label, key=f"insight_refresh_btn_{scope_type}_{scope_key}", width="stretch"):
                res = generate_and_save_insight(
                    db_path,
                    scope_type=scope_type,
                    scope_key=scope_key,
                    reference_date=ref_date,
                )
                if res.saved:
                    st.session_state["insight_action_notice"] = ("success", "要約を最新データで保存しました。")
                elif res.save_reason == "stale_source_generation":
                    st.session_state["insight_action_notice"] = (
                        "warning",
                        "生成中に元データが更新されたため保存を保留しました。もう一度更新を押してください。",
                    )
                else:
                    st.session_state["insight_action_notice"] = ("info", "既に新しい要約が保存されています。")
                st.rerun()

        # 更新ボタン押下直後のワンショット通知
        notice = st.session_state.pop("insight_action_notice", None)
        if isinstance(notice, tuple) and len(notice) == 2:
            n_level, n_msg = notice
            if n_level == "success":
                st.success(str(n_msg))
            elif n_level == "warning":
                st.warning(str(n_msg))
            else:
                st.info(str(n_msg))

        # 鮮度切れ警告（保存済みかつ元データ/設定更新あり）
        if not data.is_unsaved_preview and not data.is_fresh:
            st.warning("⚠️ 元データまたは設定が更新されています。「🔄 要約を更新」で最新化できます。")

        # 1. 結論 1 行バナー（セマンティックカラー）
        hl = data.rendered.get("headline") or {}
        sev_icon = _SEVERITY_ICONS.get(data.severity, "⬜")
        hl_text = str(hl.get("template_text") or "要約データを確認できます。")
        hl_ev = " ／ ".join(str(x) for x in (hl.get("evidence_texts") or []))
        render_conclusion_banner(
            level=data.severity,
            headline=f"{sev_icon} {hl_text}",
            detail=hl_ev,
        )

        # 2. 要因候補・注力チャネル（2 列コンパクト）
        _render_key_points(data.rendered)

        # 3. 推奨深掘り遷移ボタン（最大 2 件）
        _render_action_buttons(
            list(data.rendered.get("recommended_actions") or []),
            scope_key=scope_key,
            on_navigate_insight=on_navigate_insight,
        )

        # 4. 検証ステータス行（控えめスレート）＋ 生成情報・検証詳細ポップオーバー
        c_stat, c_pop = st.columns([3.4, 1.3])
        with c_stat:
            st.markdown(
                f'<div style="font-size:0.78rem;color:#475569;padding-top:6px;">'
                f"{html.escape(format_verification_status_line(data))}</div>",
                unsafe_allow_html=True,
            )
        with c_pop:
            render_generation_details_popover(data)

        # 5. 参照元ファクト一覧表（折りたたみ・3 件目以降の要約ポイントも内包）
        render_fact_evidence_expander(data, max_visible_points=_MAX_VISIBLE_POINTS)
