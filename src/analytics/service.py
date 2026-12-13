"""Streamlit 非依存のヘッドレス分析サービス層（ファサード）。

UI 層（src/ui/components/cache.py）から SQL 絞り込み読込・先行ルックバック・
同一 LP 重複除外・結論判定ロジックを分離し、将来の O-1（アラート通知）・
O-2（LLM 要約）・O-3（着地予測）やバッチ処理から直接再利用できる構造を提供する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.analytics.channel_metrics import DashboardAnalysisResult, analyze_term_dashboard
from src.analytics.constants import (
    FLOAT_CMP_TOL,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    FUNNEL_VOLUME_CRITICAL_THRESHOLD,
    FUNNEL_VOLUME_WARNING_THRESHOLD,
)
from src.analytics.forecast import (
    BacktestReport,
    ForecastAnalysisResult,
    ForecastConfig,
    compute_all_term_forecasts,
    run_backtest,
)
from src.analytics.funnel import (
    FunnelVolumeContext,
    WorstRollingWindowFact,
    find_completed_terms,
    find_lowest_completion_7d_window,
    find_previous_term,
)
from src.analytics.progress import ReferenceCurveModel, compute_term_progress_table
from src.analytics.term_comparison import (
    TermComparisonResult,
    build_term_comparison,
    list_previous_terms,
)
from src.db.repository import (
    get_reference_date,
    load_ads_daily,
    load_ads_daily_for_progress,
    load_applications_daily,
    load_applications_daily_for_progress,
    load_course_master,
    load_forecast_inputs_snapshot,
    load_ga4_daily,
    load_ga4_daily_presence_summary,
    load_lp_ga4_channels,
    load_lp_ga4_date_bounds,
    load_term_channel_funnel_summaries,
    load_term_common_max_date,
    load_term_ga4_overall_summaries,
    load_term_source_max_dates,
    term_has_any_in_period_data,
)
from src.db.schema import DEFAULT_DB_PATH


@dataclass(frozen=True)
class FunnelConclusion:
    """R-1 ファネル分析の冒頭結論サマリー評価結果。"""

    level: str  # "danger" | "warning" | "ok" | "info"
    headline: str
    detail: str
    worst_window: WorstRollingWindowFact


def _resolve_reference_date(db_path: Path | str, reference_date: str | None) -> str:
    if reference_date is not None:
        return str(reference_date)
    ref = get_reference_date(db_path)
    if ref is None:
        raise ValueError("基準日（取り込み済み実績データ）が存在しません。")
    return ref


def run_progress_analysis(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_date: str | None = None,
) -> tuple[pd.DataFrame, ReferenceCurveModel]:
    """M-3（目標進捗一覧）を SQL インデックス集約でヘッドレス実行する。"""
    ref_date = _resolve_reference_date(db_path, reference_date)
    master_df = load_course_master(db_path)
    apps_df = load_applications_daily_for_progress(db_path)
    ads_df = load_ads_daily_for_progress(db_path)
    ga4_presence_df = load_ga4_daily_presence_summary(db_path)
    return compute_term_progress_table(
        master_df=master_df,
        apps_df=apps_df,
        ads_df=ads_df,
        reference_date=ref_date,
        ga4_df=ga4_presence_df,
    )


def load_term_filter_metadata(
    db_path: Path | str,
    course_id: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    eff_rec_end: str,
) -> dict[str, object]:
    """選択講座の期間・チャネル初期化およびデータ源別最新日メタ情報をインデックス検索で取得する。"""
    lp_min_date, lp_max_date = load_lp_ga4_date_bounds(db_path, landing_page=landing_page)
    lp_channels = load_lp_ga4_channels(db_path, landing_page=landing_page)
    common_max_date = load_term_common_max_date(
        db_path,
        course_id=course_id,
        term_id=term_id,
        landing_page=landing_page,
        start_date=rec_start,
        end_date=eff_rec_end,
    )
    source_max = load_term_source_max_dates(
        db_path,
        course_id=course_id,
        term_id=term_id,
        landing_page=landing_page,
        start_date=rec_start,
        end_date=eff_rec_end,
    )
    return {
        "lp_min_date": lp_min_date,
        "lp_max_date": lp_max_date,
        "lp_channels": lp_channels,
        "common_max_date": common_max_date,
        "apps_max_date": source_max["apps_max_date"],
        "ga4_max_date": source_max["ga4_max_date"],
        "ads_max_date": source_max["ads_max_date"],
    }


def run_dashboard_analysis(
    db_path: Path | str,
    term_id: str,
    start_date: str,
    end_date: str,
    selected_channels: Iterable[str] | None = None,
    reference_date: str | None = None,
) -> DashboardAnalysisResult:
    """M-2（チャネル別ダッシュボード）および R-1 共通集計をヘッドレス実行する。"""
    ref_date = _resolve_reference_date(db_path, reference_date)
    master_df = load_course_master(db_path)
    matched = master_df[master_df["term_id"] == term_id]
    if matched.empty:
        raise ValueError(f"募集回が見つかりません: {term_id}")
    term_row = matched.iloc[0]
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])

    # 7 日ローリング合算の先頭 6 日間を正確に算出するため、募集開始日境界を守りつつ最大 6 日前から先行取得する
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    minus_6d = (start_dt - timedelta(days=6)).strftime("%Y-%m-%d")
    lookback_start = max(rec_start, minus_6d) if start_date >= rec_start else minus_6d

    ga4_df = load_ga4_daily(
        db_path,
        landing_page=lp,
        start_date=lookback_start,
        end_date=end_date,
    )
    apps_df = load_applications_daily(
        db_path,
        term_id=term_id,
        start_date=lookback_start,
        end_date=end_date,
    )
    # 媒体中抜け欠損の正確な判定（first_d < d < last_d）のため、選択講座のみ募集回全期間の広告行を取得する
    ads_df = load_ads_daily(db_path, term_id=term_id)
    rec_end = str(term_row["recruitment_end"])
    has_in_period = term_has_any_in_period_data(
        db_path,
        course_id=str(term_row["course_id"]),
        term_id=term_id,
        landing_page=lp,
        start_date=rec_start,
        end_date=min(rec_end, ref_date),
    )

    return analyze_term_dashboard(
        term_row=term_row,
        ga4_full_df=ga4_df,
        ads_full_df=ads_df,
        apps_full_df=apps_df,
        start_date=start_date,
        end_date=end_date,
        selected_channels=list(selected_channels) if selected_channels is not None else None,
        reference_date=ref_date,
        master_df=master_df,
        term_has_in_period_data=has_in_period,
    )


def load_completed_funnel_benchmarks(
    db_path: Path | str,
    reference_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """全完了済み募集回（term_id 非依存）の R-1 ベンチマーク用チャネル別・全体サマリーを一括取得する。

    term_id に依存しないキャッシュ単位へ分離することで、100 万行級 DB での講座切替時に
    全完了回 SQL を毎回再実行するボトルネックを解消する。
    """
    ref_date = _resolve_reference_date(db_path, reference_date)
    master_df = load_course_master(db_path)
    completed_df = find_completed_terms(master_df, ref_date, exclude_term_id=None)
    comp_ids = [str(t) for t in completed_df["term_id"]]
    if not comp_ids:
        empty_ch = pd.DataFrame(
            columns=["term_id", "course_id", "channel_group", "sessions", "form_start", "application_submit"]
        )
        empty_ov = pd.DataFrame(
            columns=["term_id", "course_id", "active_days", "sessions", "form_start", "application_submit"]
        )
        return empty_ch, empty_ov

    ch_summaries = load_term_channel_funnel_summaries(db_path, term_ids=comp_ids)
    ov_summaries = load_term_ga4_overall_summaries(db_path, term_ids=comp_ids)
    return ch_summaries, ov_summaries


def run_funnel_auxiliary_analysis(
    db_path: Path | str,
    term_id: str,
    reference_date: str | None = None,
    completed_channel_summaries: pd.DataFrame | None = None,
    completed_overall_summaries: pd.DataFrame | None = None,
) -> dict[str, object]:
    """R-1 ファネル分析の過去ベンチマーク・入口ボリューム（量の視点）用データをヘッドレス算出する。"""
    ref_date = _resolve_reference_date(db_path, reference_date)
    master_df = load_course_master(db_path)
    term_rows = master_df[master_df["term_id"] == term_id]
    if term_rows.empty:
        return {
            "term_channel_summaries": pd.DataFrame(),
            "completed_overall_summaries": pd.DataFrame(),
            "term_all_ch_daily_sessions": pd.DataFrame(columns=["date", "sessions"]),
            "term_overall_actual_cvr": None,
            "excluded_overlap_days": 0,
        }
    term_row = term_rows.iloc[0]
    course_id = str(term_row["course_id"])
    lp = str(term_row["landing_page"])
    rec_start = str(term_row["recruitment_start"])
    rec_end = str(term_row["recruitment_end"])

    # 全完了回ベンチマーク（事前キャッシュ済みを受け取れば SQL 再実行ゼロ）
    if completed_channel_summaries is None or completed_overall_summaries is None:
        comp_ch, comp_ov = load_completed_funnel_benchmarks(db_path, reference_date=ref_date)
    else:
        comp_ch = completed_channel_summaries
        comp_ov = completed_overall_summaries

    # 前回募集回が未完了（comp_ch に含まれない）場合のみ、その 1 回分を追加取得
    term_channel_summaries = comp_ch
    prev_row = find_previous_term(master_df, term_id)
    if prev_row is not None:
        prev_tid = str(prev_row["term_id"])
        existing_tids = set(comp_ch["term_id"].astype(str)) if not comp_ch.empty else set()
        if prev_tid not in existing_tids:
            extra_prev = load_term_channel_funnel_summaries(db_path, term_ids=[prev_tid])
            if not extra_prev.empty:
                term_channel_summaries = (
                    pd.concat([comp_ch, extra_prev], ignore_index=True)
                    if not comp_ch.empty
                    else extra_prev
                )

    completed_ov_excl = (
        comp_ov[comp_ov["term_id"] != str(term_id)].reset_index(drop=True)
        if not comp_ov.empty
        else comp_ov
    )

    # 基準日が募集開始前の場合は、未来の実績を参照せず空の集計範囲として返す
    if ref_date < rec_start:
        return {
            "term_channel_summaries": term_channel_summaries,
            "completed_overall_summaries": completed_ov_excl,
            "term_all_ch_daily_sessions": pd.DataFrame(columns=["date", "sessions"]),
            "term_overall_actual_cvr": None,
            "excluded_overlap_days": 0,
        }
    eff_end = min(rec_end, ref_date)

    # 量の視点用：募集期間全体（開始日〜基準日）の全チャネル日次セッションと全体実申込 CVR を算出
    # M-2 と帰属条件を共通化：同一 LP の他募集回と重複する GA4 日を除外し、申込は (course_id, term_id) で照合する
    ga4_term = load_ga4_daily(
        db_path,
        landing_page=lp,
        start_date=rec_start,
        end_date=eff_end,
    )
    excluded_overlap_days = 0
    if not ga4_term.empty:
        other_lp_terms = master_df[
            (master_df["landing_page"] == lp) & (master_df["term_id"] != term_id)
        ]
        if not other_lp_terms.empty:
            overlap_mask = pd.Series(False, index=ga4_term.index)
            for other in other_lp_terms.itertuples(index=False):
                overlap_mask = overlap_mask | (
                    (ga4_term["date"] >= str(other.recruitment_start))
                    & (ga4_term["date"] <= str(other.recruitment_end))
                )
            excluded_overlap_days = int(ga4_term.loc[overlap_mask, "date"].nunique())
            if excluded_overlap_days > 0:
                ga4_term = ga4_term[~overlap_mask].copy()

    apps_term = load_applications_daily(
        db_path,
        term_id=term_id,
        start_date=rec_start,
        end_date=eff_end,
    )
    if not apps_term.empty and "course_id" in apps_term.columns:
        apps_term = apps_term[apps_term["course_id"] == course_id].copy()

    if not ga4_term.empty:
        daily_sessions = (
            ga4_term.groupby("date", as_index=False)["sessions"]
            .sum()
            .sort_values("date")
            .reset_index(drop=True)
        )
    else:
        daily_sessions = pd.DataFrame(columns=["date", "sessions"])

    term_overall_actual_cvr: float | None = None
    if not daily_sessions.empty and not apps_term.empty:
        common_dates = set(daily_sessions["date"]) & set(apps_term["date"])
        if common_dates:
            c_apps = float(apps_term.loc[apps_term["date"].isin(common_dates), "applications"].sum())
            c_sess = float(
                daily_sessions.loc[daily_sessions["date"].isin(common_dates), "sessions"].sum()
            )
            if c_sess > 0:
                term_overall_actual_cvr = c_apps / c_sess

    return {
        "term_channel_summaries": term_channel_summaries,
        "completed_overall_summaries": completed_ov_excl,
        "term_all_ch_daily_sessions": daily_sessions,
        "term_overall_actual_cvr": term_overall_actual_cvr,
        "excluded_overlap_days": excluded_overlap_days,
    }


def _build_volume_shortage_conclusion(
    *,
    volume_ctx: FunnelVolumeContext,
    course_name: str,
    term_id: str,
    worst_summary: WorstRollingWindowFact,
    is_critical: bool,
) -> FunnelConclusion:
    """入口ボリューム不足（赤／黄）の結論サマリーを整形して返す。"""
    rec_txt = (
        f"{volume_ctx.recent_7d_daily_sessions:,.0f} /日"
        if volume_ctx.recent_7d_daily_sessions is not None
        else "—"
    )
    req_txt = (
        f"{volume_ctx.required_daily_sessions_estimate:,.0f} /日"
        if volume_ctx.required_daily_sessions_estimate is not None
        else "—"
    )
    ratio_pct = (volume_ctx.daily_session_sufficiency_ratio or 0.0) * 100.0
    common_prefix = (
        f"終点 {volume_ctx.recent_7d_window_end} の直近 7 日平均（取得 {volume_ctx.recent_7d_days}/7 日）："
        f"{rec_txt} vs 必要目安 {req_txt}【推定値】。"
    )
    if is_critical:
        return FunnelConclusion(
            level="danger",
            headline=f"🔴 {course_name}（{term_id}）：集客人数（セッション）が大きく不足しています（充足率 {ratio_pct:.1f}%）",
            detail=(
                f"{common_prefix}"
                "申込率が平常水準であれば、LP 改修より集客量・広告投下の拡大が最優先です。"
                "（※ 全体の進捗判定は「目標進捗一覧」をご確認ください）"
            ),
            worst_window=worst_summary,
        )
    return FunnelConclusion(
        level="warning",
        headline=f"🟡 {course_name}（{term_id}）：直近の集客ペースが目標目安をやや下回っています（充足率 {ratio_pct:.1f}%）",
        detail=(
            f"{common_prefix}"
            "※ 本診断は直近 7 日の集客量のみの評価です（U 字型推移の中盤では、目標進捗一覧が 🟢 順調でも 100% 未満になり得ます）。"
        ),
        worst_window=worst_summary,
    )


def evaluate_funnel_conclusion(
    res: DashboardAnalysisResult,
    volume_ctx: FunnelVolumeContext,
    course_name: str,
    selected_channels: list[str],
    hide_unassigned: bool = True,
) -> FunnelConclusion:
    """R-1 ファネル分析の冒頭結論サマリー（赤／黄／緑／判定不能グレー）を算出する（UI 非依存）。"""
    term_id = res.overall.term_id
    period_label = f"{res.overall.start_date}〜{res.overall.end_date}"
    worst_summary = find_lowest_completion_7d_window(
        channel_daily_df=res.channel_daily_df,
        display_start_date=res.overall.start_date,
        display_end_date=res.overall.end_date,
        hide_unassigned=hide_unassigned,
        min_form_start=FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    )
    vol_ratio = volume_ctx.daily_session_sufficiency_ratio
    vol_judged = volume_ctx.is_active_term and vol_ratio is not None
    comp_judged = worst_summary.available and (worst_summary.diff_pt is not None)
    ch_scope_txt = (
        f"選択 {len(selected_channels)} チャネル"
        + ("・Unassigned 除外" if hide_unassigned else "・Unassigned 含む")
    )

    if not res.overall.has_ga4_data:
        return FunnelConclusion(
            level="info",
            headline=f"⬜ {course_name}（{term_id}）：選択期間の GA4 データが未取得です",
            detail=f"対象期間：{period_label}。集計期間を見直すか、データ取り込み画面から GA4 CSV を投入してください。",
            worst_window=worst_summary,
        )
    if len(selected_channels) == 0:
        return FunnelConclusion(
            level="info",
            headline=f"⬜ {course_name}（{term_id}）：流入チャネルが未選択のため判定できません",
            detail="下の「③ 流入チャネルで絞り込み」から 1 つ以上のチャネルを選択してください。",
            worst_window=worst_summary,
        )
    if vol_judged and (vol_ratio + FLOAT_CMP_TOL) < FUNNEL_VOLUME_CRITICAL_THRESHOLD:  # type: ignore[operator]
        return _build_volume_shortage_conclusion(
            volume_ctx=volume_ctx,
            course_name=course_name,
            term_id=term_id,
            worst_summary=worst_summary,
            is_critical=True,
        )
    if comp_judged and worst_summary.diff_pt <= -0.03:  # type: ignore[operator]
        return FunnelConclusion(
            level="warning",
            headline=(
                f"🟡 {course_name}（{term_id}）：{worst_summary.window_start}〜{worst_summary.window_end} に"
                f"フォーム後の申込完了率（②）が大きく低下しています（{worst_summary.completion_rate * 100:.1f}%｜期間平均比 {worst_summary.diff_pt * 100:+.1f}pt）"
            ),
            detail=(
                f"対象：{period_label}（{ch_scope_txt}）。"
                "下の「3. 時期別の変化」で、全チャネル一斉の低下（フォーム障害疑い）か特定チャネルのみの低下かを確認してください。"
            ),
            worst_window=worst_summary,
        )
    if vol_judged and (vol_ratio + FLOAT_CMP_TOL) < FUNNEL_VOLUME_WARNING_THRESHOLD:  # type: ignore[operator]
        return _build_volume_shortage_conclusion(
            volume_ctx=volume_ctx,
            course_name=course_name,
            term_id=term_id,
            worst_summary=worst_summary,
            is_critical=False,
        )
    if not vol_judged and not comp_judged:
        return FunnelConclusion(
            level="info",
            headline=f"⬜ {course_name}（{term_id}）：判定材料が不足しているため自動判定を行っていません",
            detail=(
                f"対象：{period_label}（{ch_scope_txt}）。"
                f"{worst_summary.note}（入口ボリューム判定は募集中かつ直近 7 日データ・実申込 CVR 取得時のみ対象）"
            ),
            worst_window=worst_summary,
        )

    judged_items: list[str] = []
    unjudged_items: list[str] = []
    if vol_judged:
        judged_items.append(
            f"入口ボリューム（終点 {volume_ctx.recent_7d_window_end}・充足率 {vol_ratio * 100:.1f}%）"  # type: ignore[operator]
        )
    elif volume_ctx.is_active_term:
        unjudged_items.append("入口ボリューム（データ不足）")
    if comp_judged:
        judged_items.append(f"②申込完了率 7 日合算（{period_label}・{ch_scope_txt}）")
    else:
        unjudged_items.append("②申込完了率 7 日合算（期間/母数不足）")
    unjudged_txt = f" ／ 未判定：{'・'.join(unjudged_items)}" if unjudged_items else ""
    return FunnelConclusion(
        level="ok",
        headline=f"🟢 {course_name}（{term_id}）：判定可能な指標で大きな悪化サインは検知されていません",
        detail=f"判定済み：{'、'.join(judged_items)}{unjudged_txt}。下の「2. チャネル別の特徴」で効率差を確認できます。",
        worst_window=worst_summary,
    )


def run_term_comparison_analysis(
    db_path: Path | str,
    term_id: str,
    compare_term_id: str | None = None,
    reference_date: str | None = None,
    curve_model: ReferenceCurveModel | None = None,
) -> TermComparisonResult:
    """R-3（前回募集比較）を SQL 絞り込み取得でヘッドレス実行する。"""
    ref_date = _resolve_reference_date(db_path, reference_date)
    master_df = load_course_master(db_path)
    target_rows = master_df[master_df["term_id"] == term_id]
    if target_rows.empty:
        raise ValueError(f"募集回が見つかりません: {term_id}")
    cur_row = target_rows.iloc[0]

    prev_candidates = list_previous_terms(master_df, term_id)
    prev_row: pd.Series | None = None
    if not prev_candidates.empty:
        if compare_term_id is not None:
            matched = prev_candidates[prev_candidates["term_id"] == compare_term_id]
            prev_row = matched.iloc[0] if not matched.empty else prev_candidates.iloc[0]
        else:
            prev_row = prev_candidates.iloc[0]

    target_term_rows = [cur_row] + ([prev_row] if prev_row is not None else [])
    apps_parts: list[pd.DataFrame] = []
    ga4_parts: list[pd.DataFrame] = []
    ads_parts: list[pd.DataFrame] = []

    for row in target_term_rows:
        tid = str(row["term_id"])
        lp = str(row["landing_page"])
        rec_start = str(row["recruitment_start"])
        rec_end = str(row["recruitment_end"])
        eff_end = min(rec_end, ref_date)
        if rec_start <= eff_end:
            apps_parts.append(
                load_applications_daily(db_path, term_id=tid, start_date=rec_start, end_date=eff_end)
            )
            ga4_parts.append(
                load_ga4_daily(db_path, landing_page=lp, start_date=rec_start, end_date=eff_end)
            )
            ads_parts.append(load_ads_daily(db_path, term_id=tid))

    apps_df = (
        pd.concat(apps_parts, ignore_index=True)
        if apps_parts
        else pd.DataFrame(columns=["date", "course_id", "term_id", "applications"])
    )
    ga4_df = (
        pd.concat(ga4_parts, ignore_index=True).drop_duplicates(
            subset=["date", "landing_page", "channel_group"]
        )
        if ga4_parts
        else pd.DataFrame(
            columns=[
                "date",
                "landing_page",
                "channel_group",
                "sessions",
                "total_users",
                "new_users",
                "engaged_sessions",
                "form_start",
                "application_submit",
            ]
        )
    )
    ads_df = (
        pd.concat(ads_parts, ignore_index=True)
        if ads_parts
        else pd.DataFrame(
            columns=[
                "date",
                "platform",
                "campaign_name",
                "course_id",
                "term_id",
                "impressions",
                "clicks",
                "cost_jpy",
                "platform_conversions",
            ]
        )
    )

    resolved_curve = curve_model
    if prev_row is None and resolved_curve is None:
        _, resolved_curve = run_progress_analysis(db_path, reference_date=ref_date)

    return build_term_comparison(
        master_df=master_df,
        term_id=term_id,
        apps_df=apps_df,
        ga4_df=ga4_df,
        ads_df=ads_df,
        reference_date=ref_date,
        curve_model=resolved_curve,
        compare_term_id=str(prev_row["term_id"]) if prev_row is not None else None,
    )


def run_forecast_analysis(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_date: str | None = None,
    config: ForecastConfig | None = None,
) -> ForecastAnalysisResult:
    """O-3（着地予測・フォーキャスト）を単一スナップショット（基準日上限付き申込＋マスタ）でヘッドレス実行する。"""
    ref_date, master_df, apps_df = load_forecast_inputs_snapshot(
        db_path=db_path, reference_date=reference_date
    )
    if ref_date is None:
        raise ValueError("基準日（取り込み済み実績データ）が存在しません。")
    return compute_all_term_forecasts(
        master_df=master_df,
        apps_df=apps_df,
        reference_date=ref_date,
        config=config,
    )


def run_forecast_backtest(
    db_path: Path | str = DEFAULT_DB_PATH,
    reference_date: str | None = None,
    config: ForecastConfig | None = None,
) -> BacktestReport:
    """O-3 バックテスト（時系列順・LOO・LOCO）を単一スナップショットでヘッドレス実行する。"""
    ref_date, master_df, apps_df = load_forecast_inputs_snapshot(
        db_path=db_path, reference_date=reference_date
    )
    if ref_date is None:
        raise ValueError("基準日（取り込み済み実績データ）が存在しません。")
    return run_backtest(
        master_df=master_df,
        apps_df=apps_df,
        reference_date=ref_date,
        config=config,
    )
