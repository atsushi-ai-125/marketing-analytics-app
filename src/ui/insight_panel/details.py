"""O-2 インサイト要約パネルの詳細表示（参照元ファクト一覧表・生成情報＆検証詳細ポップオーバー）。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.insights import (
    GENERATION_MODE_BEDROCK,
    GENERATION_MODE_DETERMINISTIC,
    GENERATION_MODE_TEMPLATE,
)
from src.ui.insight_panel.data import InsightDisplayData

_KIND_LABELS: dict[str, str] = {
    "fact": "観測事実",
    "diagnosis": "診断",
    "hypothesis_hint": "確認ポイント",
}

_STALE_REASON_LABELS: dict[str, str] = {
    "source_generation_changed": "元データまたはアラート設定が更新されています",
    "prompt_version_changed": "要約ロジックの版が更新されています",
    "config_version_changed": "分析定義の版が更新されています",
    "not_saved": "未保存プレビュー",
}


def format_mode_label(generation_mode: str) -> str:
    """生成モードの日本語ラベルを返す。"""
    if generation_mode == GENERATION_MODE_BEDROCK:
        return "AI生成（Bedrock）"
    if generation_mode == GENERATION_MODE_DETERMINISTIC:
        return "定型分析要約"
    if generation_mode == GENERATION_MODE_TEMPLATE:
        return "定型要約（AIフォールバック）"
    return generation_mode


def format_verification_status_line(data: InsightDisplayData) -> str:
    """仕様 4.2 準拠の控えめな検証ステータス 1 行テキストを返す（状態色と競合させない）。"""
    mode_label = format_mode_label(data.generation_mode)
    checked = int(data.verification.get("checked_fact_count") or 0)
    passed = bool(data.verification.get("passed"))

    if checked == 0:
        ver_part = "検証対象なし"
    elif passed:
        ver_part = f"✓ 引用根拠 {checked}/{checked}件一致（指標・単位・推定区分を確認済み）"
    else:
        ver_part = f"要確認（検証対象 {checked}件）"

    suffix = " ｜ 未保存プレビュー" if data.is_unsaved_preview else ""
    return f"{mode_label} ｜ {ver_part} ｜ 基準日 {data.reference_date}{suffix}"


def _format_fact_period(fact: dict[str, Any]) -> str:
    p_start = fact.get("period_start")
    p_end = fact.get("period_end")
    if p_start and p_end:
        return f"{p_start} 〜 {p_end}" if p_start != p_end else str(p_start)
    if p_end:
        return f"〜 {p_end}"
    if p_start:
        return str(p_start)
    return "—"


def build_fact_evidence_dataframe(data: InsightDisplayData) -> pd.DataFrame:
    """要約で引用した根拠ファクト（優先表示）および全ファクトの一覧 DataFrame を構築する。"""
    raw_facts = data.fact_pack.get("facts") or []
    ref_ids = list(data.verification.get("referenced_fact_ids") or [])
    ref_order = {fid: idx for idx, fid in enumerate(ref_ids)}

    ordered = sorted(
        (f for f in raw_facts if isinstance(f, dict)),
        key=lambda f: (0 if str(f.get("fact_id")) in ref_order else 1, ref_order.get(str(f.get("fact_id")), 999)),
    )
    rows: list[dict[str, str]] = []
    for f in ordered:
        fid = str(f.get("fact_id") or "")
        is_ref = fid in ref_order
        rows.append(
            {
                "引用": "✓" if is_ref else "—",
                "ID": fid,
                "区分": _KIND_LABELS.get(str(f.get("kind") or ""), str(f.get("kind") or "")),
                "種別": str(f.get("metric_badge") or "—"),
                "対象期間": _format_fact_period(f),
                "検証済み根拠テキスト": str(f.get("rendered_text") or ""),
            }
        )
    return pd.DataFrame(rows)


def _render_overflow_points(data: InsightDisplayData, max_visible_points: int) -> None:
    """カード上で省略された 3 件目以降の要因・注力チャネル要点（要約文・引用 ID・根拠）を描画する。"""
    extra_factors = list(data.rendered.get("factor_candidates") or [])[max_visible_points:]
    extra_channels = list(data.rendered.get("channel_highlights") or [])[max_visible_points:]
    if not extra_factors and not extra_channels:
        return

    st.markdown("**追加の要約ポイント（3 件目以降）**")
    lines: list[str] = []
    for section_label, items in (("要因・確認", extra_factors), ("注力チャネル", extra_channels)):
        for item in items:
            text = str(item.get("template_text") or "")
            fids = [str(fid) for fid in (item.get("fact_ids") or []) if fid]
            fid_tag = f"（引用: `{', '.join(fids)}`）" if fids else ""
            ev_texts = [str(ev) for ev in (item.get("evidence_texts") or []) if ev]
            ev_part = f"  \n  根拠：{' ／ '.join(ev_texts)}" if ev_texts else ""
            lines.append(f"- **[{section_label}]** {text}{fid_tag}{ev_part}")
    st.markdown("\n".join(lines))
    st.markdown("**参照元ファクト一覧**")


def render_fact_evidence_expander(data: InsightDisplayData, *, max_visible_points: int = 2) -> None:
    """参照元ファクト一覧表（および 3 件目以降の省略要約ポイント）を折りたたみで表示する。"""
    ref_count = len(data.verification.get("referenced_fact_ids") or [])
    total_count = len(data.fact_pack.get("facts") or [])
    label = f"📋 要約の根拠・参照数値一覧を見る（引用 {ref_count}件 ／ 全 {total_count}件）"
    with st.expander(label, expanded=False):
        _render_overflow_points(data, max_visible_points)
        df = build_fact_evidence_dataframe(data)
        if df.empty:
            st.caption("参照元の確定ファクトはありません。")
            return
        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "引用": st.column_config.TextColumn("引用", width="small"),
                "ID": st.column_config.TextColumn("ID", width="small"),
                "区分": st.column_config.TextColumn("区分", width="small"),
                "種別": st.column_config.TextColumn("種別", width="small"),
                "対象期間": st.column_config.TextColumn("対象期間", width="medium"),
                "検証済み根拠テキスト": st.column_config.TextColumn("検証済み根拠テキスト", width="large"),
            },
        )
        st.caption(
            "※ 数値・単位・比較期間・【推定】ラベルはすべて既存分析層（Python）で確定した根拠ファクトをそのまま表示しています。"
        )


def render_generation_details_popover(data: InsightDisplayData) -> None:
    """生成メタ情報・鮮度状態・検証詳細をポップオーバーで表示する。"""
    ver = data.verification
    with st.popover("❓ 生成情報・検証詳細", width="stretch"):
        st.markdown("**生成情報**")
        state_txt = "未保存プレビュー" if data.is_unsaved_preview else ("最新（保存済み）" if data.is_fresh else "要更新（元データ変更あり）")
        lines = [
            f"- 生成方式: `{format_mode_label(data.generation_mode)}`",
            f"- 使用モデル: `{data.model_id}`",
            f"- 保存・鮮度状態: {state_txt}",
            f"- 基準日: `{data.reference_date}` / 版: `{data.prompt_version}` (`{data.config_version}`)",
            f"- 生成時刻: `{data.created_at or '未保存（即時プレビュー）'}`",
            f"- 生成時間: `{data.latency_ms} ms`",
        ]
        if data.input_tokens > 0 or data.output_tokens > 0:
            lines.append(f"- トークン数: 入力 `{data.input_tokens}` / 出力 `{data.output_tokens}`（再試行 `{data.retry_count}` 回）")
        if data.fallback_reason:
            lines.append(f"- フォールバック理由: `{data.fallback_reason}`")
        st.markdown("\n".join(lines))

        if data.stale_reasons and not data.is_unsaved_preview:
            st.markdown("**更新が推奨される理由**")
            for r in data.stale_reasons:
                st.markdown(f"- {_STALE_REASON_LABELS.get(r, r)}")

        st.markdown("**自動検証結果**")
        p1_hit = int(ver.get("priority1_must_hit") or 0)
        p1_total = int(ver.get("priority1_must_total") or 0)
        m_hit = int(ver.get("must_mention_hit") or 0)
        m_total = int(ver.get("must_mention_total") or 0)
        st.markdown(
            "\n".join(
                [
                    f"- 検証結果: `{'PASS' if ver.get('passed') else 'FAIL'}`",
                    f"- 引用根拠数: `{ver.get('checked_fact_count', 0)} 件`",
                    f"- 最優先事象（P1）網羅: `{p1_hit}/{p1_total}`",
                    f"- 重要事象網羅: `{m_hit}/{m_total}`",
                ]
            )
        )
        warnings = ver.get("warnings") or []
        if warnings:
            st.markdown("**検証時の補足警告**")
            for w in warnings:
                st.markdown(f"- `{w.get('code')}`: {w.get('message')}")
