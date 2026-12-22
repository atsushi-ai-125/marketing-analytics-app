"""O-2 許可遷移先リスト（allowed_transitions）の生成・成立条件フィルタ。

成立しない遷移先（終了回→着地予測、初回講座→前回比較、アラート0件→アラート画面等）を
Python 側で事前に除外し、LLM が遷移先を捏造しない構造を担保する。
"""

from __future__ import annotations

from dataclasses import dataclass

from src.insights.models import (
    AllowedTransition,
    PAGE_KEY_ALERTS,
    PAGE_KEY_COMPARISON,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
    PAGE_KEY_IMPORT,
)


@dataclass(frozen=True)
class TermTransitionContext:
    """1 募集回の遷移可否判定に必要な成立条件コンテキスト。"""

    term_id: str
    course_name: str
    term_state: str  # "募集中" | "終了" | "募集前"
    start_date: str
    end_date: str
    has_ga4_data: bool
    has_ads_data: bool
    has_previous_term: bool
    has_alerts: bool
    has_data_issues: bool
    focus_channels: tuple[str, ...] = ()
    focus_period: tuple[str, str] | None = None
    funnel_focus_period: tuple[str, str] | None = None


def _number_transitions(raw: list[AllowedTransition]) -> tuple[AllowedTransition, ...]:
    """重複候補を除外し T01, T02, ... と連番採番する。"""
    seen: set[tuple[str, str | None, str | None, str | None, tuple[str, ...]]] = set()
    numbered: list[AllowedTransition] = []
    for item in raw:
        key = (item.page_key, item.term_id, item.start_date, item.end_date, item.channels)
        if key in seen:
            continue
        seen.add(key)
        tid = f"T{len(numbered) + 1:02d}"
        numbered.append(
            AllowedTransition(
                transition_id=tid,
                page_key=item.page_key,
                label=item.label,
                term_id=item.term_id,
                start_date=item.start_date,
                end_date=item.end_date,
                channels=item.channels,
                reason_hint=item.reason_hint,
            )
        )
    return tuple(numbered)


def build_term_allowed_transitions(
    ctx: TermTransitionContext,
    *,
    has_unacknowledged_alerts: bool = False,
) -> tuple[AllowedTransition, ...]:
    """講座別 Fact Pack 用の許可遷移リストを生成する。"""
    candidates: list[AllowedTransition] = []
    short_name = f"{ctx.course_name}（{ctx.term_id}）"

    # 1. チャネル別ダッシュボード（GA4 または広告データ存在時のみ）
    if ctx.has_ga4_data or ctx.has_ads_data:
        dash_start, dash_end = ctx.focus_period if ctx.focus_period else (ctx.start_date, ctx.end_date)
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_DASHBOARD,
                label=f"📈 {ctx.course_name}をチャネル別で確認 →",
                term_id=ctx.term_id,
                start_date=dash_start,
                end_date=dash_end,
                channels=ctx.focus_channels,
                reason_hint=(
                    f"{short_name} のチャネル別セッション・CVR・CPA 推移を確認する"
                    + (f"（注目チャネル: {', '.join(ctx.focus_channels)}）" if ctx.focus_channels else "")
                ),
            )
        )
        # 注目チャネル絞り込み版と全期間版が異なる場合、全期間版も許可候補へ追加
        if ctx.focus_channels or ctx.focus_period:
            candidates.append(
                AllowedTransition(
                    transition_id="",
                    page_key=PAGE_KEY_DASHBOARD,
                    label=f"📈 {ctx.course_name}の全期間チャネル推移を見る →",
                    term_id=ctx.term_id,
                    start_date=ctx.start_date,
                    end_date=ctx.end_date,
                    channels=(),
                    reason_hint=f"{short_name} の募集期間全体のチャネル推移を確認する",
                )
            )

    # 2. ファネル分析（GA4 データ存在時のみ）
    if ctx.has_ga4_data:
        f_start, f_end = (
            ctx.funnel_focus_period if ctx.funnel_focus_period else (ctx.start_date, ctx.end_date)
        )
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_FUNNEL,
                label=f"🔍 {ctx.course_name}のファネル分析を確認 →",
                term_id=ctx.term_id,
                start_date=f_start,
                end_date=f_end,
                channels=(),
                reason_hint=f"{short_name} の入口ボリューム・フォーム遷移率・申込完了率を確認する",
            )
        )

    # 3. 着地予測（募集中講座のみ許可：終了回・募集前回は厳格除外）
    if ctx.term_state == "募集中":
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_FORECAST,
                label=f"🔮 {ctx.course_name}の着地予測を確認 →",
                term_id=ctx.term_id,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint=f"{short_name} の締切時点着地見込み【推定】とシナリオ幅を確認する",
            )
        )

    # 4. 前回募集比較（同一講座の前回募集回が存在する場合のみ許可）
    if ctx.has_previous_term:
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_COMPARISON,
                label=f"🔁 {ctx.course_name}を前回募集と比較 →",
                term_id=ctx.term_id,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint=f"{short_name} の前回募集回との経過揃え比較（申込・セッション・広告費）を確認する",
            )
        )

    # 5. アラート一覧（当該回アラートまたは未確認アラート存在時のみ許可）
    if ctx.has_alerts or has_unacknowledged_alerts:
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_ALERTS,
                label="🚨 アラート詳細を確認 →",
                term_id=ctx.term_id,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint=f"{short_name} に関連する検知アラートと通知履歴を確認する",
            )
        )

    # 6. データ取り込み（欠損・未取得・ソース最新日ズレがある場合のみ許可）
    if ctx.has_data_issues:
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_IMPORT,
                label="📥 データ取り込み・欠損状況を確認 →",
                term_id=None,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint="欠損日・未取得ソースの取り込み状況を確認する",
            )
        )

    return _number_transitions(candidates)


def build_overall_allowed_transitions(
    priority_term_contexts: list[TermTransitionContext],
    *,
    has_any_alerts: bool,
    has_unacknowledged_alerts: bool,
    has_data_issues: bool,
) -> tuple[AllowedTransition, ...]:
    """全体ブリーフィング Fact Pack 用の許可遷移リストを生成する。"""
    candidates: list[AllowedTransition] = []

    # 優先上位 2 講座について成立する主要遷移を許可
    for ctx in priority_term_contexts[:2]:
        short_name = f"{ctx.course_name}（{ctx.term_id}）"
        if ctx.has_ga4_data or ctx.has_ads_data:
            d_start, d_end = ctx.focus_period if ctx.focus_period else (ctx.start_date, ctx.end_date)
            candidates.append(
                AllowedTransition(
                    transition_id="",
                    page_key=PAGE_KEY_DASHBOARD,
                    label=f"📈 {ctx.course_name}をチャネル別で確認 →",
                    term_id=ctx.term_id,
                    start_date=d_start,
                    end_date=d_end,
                    channels=ctx.focus_channels,
                    reason_hint=f"{short_name} のチャネル別推移・CVR・CPA を確認する",
                )
            )
        if ctx.has_ga4_data:
            f_start, f_end = (
                ctx.funnel_focus_period if ctx.funnel_focus_period else (ctx.start_date, ctx.end_date)
            )
            candidates.append(
                AllowedTransition(
                    transition_id="",
                    page_key=PAGE_KEY_FUNNEL,
                    label=f"🔍 {ctx.course_name}のファネル分析を確認 →",
                    term_id=ctx.term_id,
                    start_date=f_start,
                    end_date=f_end,
                    channels=(),
                    reason_hint=f"{short_name} の集客ボリュームと転換率を確認する",
                )
            )
        if ctx.term_state == "募集中":
            candidates.append(
                AllowedTransition(
                    transition_id="",
                    page_key=PAGE_KEY_FORECAST,
                    label=f"🔮 {ctx.course_name}の着地予測を確認 →",
                    term_id=ctx.term_id,
                    start_date=None,
                    end_date=None,
                    channels=(),
                    reason_hint=f"{short_name} の締切時点着地見込み【推定】を確認する",
                )
            )
        if ctx.has_previous_term:
            candidates.append(
                AllowedTransition(
                    transition_id="",
                    page_key=PAGE_KEY_COMPARISON,
                    label=f"🔁 {ctx.course_name}を前回募集と比較 →",
                    term_id=ctx.term_id,
                    start_date=None,
                    end_date=None,
                    channels=(),
                    reason_hint=f"{short_name} を前回募集回と比較確認する",
                )
            )

    if has_any_alerts or has_unacknowledged_alerts:
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_ALERTS,
                label="🚨 アラート一覧を確認 →",
                term_id=None,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint="検知済みアラート・未確認緊急アラートの詳細を確認する",
            )
        )

    if has_data_issues:
        candidates.append(
            AllowedTransition(
                transition_id="",
                page_key=PAGE_KEY_IMPORT,
                label="📥 データ取り込み・欠損状況を確認 →",
                term_id=None,
                start_date=None,
                end_date=None,
                channels=(),
                reason_hint="データ源別最新日ズレ・欠損日の取り込み状況を確認する",
            )
        )

    return _number_transitions(candidates)
