"""冒頭 1 行結論サマリー自動評価ロジック（前回比較モード・他講座参考モード）。"""

from __future__ import annotations

from src.analytics.constants import (
    STATUS_DELAYED,
    STATUS_ON_TRACK,
    STATUS_WARNING,
)
from src.analytics.progress import classify_pace_status
from src.analytics.term_comparison.models import (
    ComparisonSnapshotPair,
    CrossCourseReferenceResult,
    LargestSwingFact,
    TermElapsedSeries,
)


def _format_drop_note(largest_drop: LargestSwingFact, p_apps_ref: int) -> str:
    """5 日間で前回比 -150 件以上かつ前回総申込数の 2% 以上の急落がある場合の変化点メモを生成する。"""
    if not (
        largest_drop.available
        and largest_drop.delta_diff_apps is not None
        and largest_drop.delta_diff_apps <= -150
        and p_apps_ref > 0
        and abs(largest_drop.delta_diff_apps) / p_apps_ref >= 0.02
    ):
        return ""
    date_span = (
        f"（{largest_drop.start_date_cur}〜{largest_drop.end_date_cur}）"
        if largest_drop.start_date_cur and largest_drop.end_date_cur
        else ""
    )
    return (
        f"特に Day {largest_drop.start_day}〜{largest_drop.end_day}{date_span} の"
        f"{largest_drop.window_days}日間で前回差が {largest_drop.delta_diff_apps:+,} 件悪化しています。"
    )


def _format_ad_surge_conclusion(
    label_prefix: str,
    scope_tag: str,
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
    ref_pair: ComparisonSnapshotPair,
    diff_apps: int,
    diff_ach: float,
    has_ad_missing: bool,
    budget_over: bool,
    ad_missing_note: str,
) -> tuple[str, str, str]:
    """広告費急膨張・予算超過時の warning 結論を生成する。"""
    if has_ad_missing and budget_over and ref_pair.cur.budget_utilization is not None:
        headline = (
            f"🟡 {label_prefix}：申込数は前回比 {diff_apps:+,} 件ですが、"
            f"広告費が予算を超過しています（予算消化 {ref_pair.cur.budget_utilization * 100:.1f}%・取得済み実測）"
        )
    else:
        cost_chg = ref_pair.ad_cost_change_rate
        cost_pct_txt = f"{cost_chg * 100:+.1f}%" if cost_chg is not None else "—"
        budget_txt = (
            f"・予算消化 {ref_pair.cur.budget_utilization * 100:.1f}%"
            if ref_pair.cur.budget_utilization is not None
            else ""
        )
        headline = (
            f"🟡 {label_prefix}：申込数は前回比 {diff_apps:+,} 件ですが、"
            f"広告費が大きく膨らんでいます（前回比 {cost_pct_txt}{budget_txt}）"
        )
    detail = (
        f"{scope_tag}の達成率は前回比 {diff_ach * 100:+.1f}pt"
        f"（目標 {prev.target_applications:,}→{cur.target_applications:,} 件）。{ad_missing_note}"
        "「3. 要因切り分け」と「📈 チャネル別ダッシュボード」で広告単価（CPA）の推移を確認してください。"
    )
    return ("warning", headline, detail)


def _format_final_snapshot_note(
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
    final_snap: ComparisonSnapshotPair | None,
) -> str:
    """募集日数が異なる終了回向けに、最終実績の補足テキストを生成する。"""
    if final_snap is None:
        return ""
    if (
        final_snap.cur.cum_apps is None
        or final_snap.prev.cum_apps is None
        or final_snap.cur.apps_missing_days > 0
        or final_snap.prev.apps_missing_days > 0
    ):
        return (
            f"（なお最終実績［今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日］は申込欠損"
            f"［今期 {final_snap.cur.apps_missing_days} 日／前回 {final_snap.prev.apps_missing_days} 日］のため比較保留）"
        )
    fin_apps = final_snap.diff_apps or 0
    fin_ach = (final_snap.diff_achievement_pt or 0.0) * 100.0
    return (
        f"（なお最終実績［今期 {cur.total_days} 日 vs 前回 {prev.total_days} 日］は "
        f"{fin_apps:+,} 件 ／ 達成率 {fin_ach:+.1f}pt）"
    )


def _evaluate_previous_term_conclusion(
    cur: TermElapsedSeries,
    prev: TermElapsedSeries,
    common_snap: ComparisonSnapshotPair,
    final_snap: ComparisonSnapshotPair | None,
    largest_drop: LargestSwingFact,
) -> tuple[str, str, str]:
    """同経過時点（セクション 1 KPI と同一基準）で欠損有無と勝敗を評価し、3 秒で理解できる 1 行結論を生成する。"""
    label_prefix = f"{cur.course_name}（{cur.term_id} vs 前回 {prev.term_id}）"

    ref_pair = common_snap
    scope_tag = f"同経過時点（Day {common_snap.cur.day}）"
    final_note = _format_final_snapshot_note(cur, prev, final_snap)

    if (
        ref_pair.cur.cum_apps is None
        or ref_pair.prev.cum_apps is None
        or ref_pair.cur.apps_missing_days > 0
        or ref_pair.prev.apps_missing_days > 0
    ):
        return (
            "info",
            f"⬜ {label_prefix}：申込データに未取得・欠損があるため勝敗判定を保留しています",
            (
                f"{scope_tag}の申込欠損日数：今期 {ref_pair.cur.apps_missing_days} 日"
                f" ／ 前回 {ref_pair.prev.apps_missing_days} 日。下のグラフと表で取得済み範囲をご確認ください。"
            ),
        )

    diff_apps = ref_pair.diff_apps or 0
    diff_ach = ref_pair.diff_achievement_pt or 0.0
    cost_chg = ref_pair.ad_cost_change_rate

    has_ad_missing = (
        ref_pair.cur.ad_cost_is_missing
        or ref_pair.prev.ad_cost_is_missing
        or ref_pair.cur.ad_missing_days > 0
        or ref_pair.prev.ad_missing_days > 0
    )
    budget_over = (
        not ref_pair.cur.ad_cost_is_missing
        and ref_pair.cur.budget_utilization is not None
        and ref_pair.cur.budget_utilization > 1.0
    )
    cost_ratio_surge = (not has_ad_missing) and (cost_chg is not None and cost_chg >= 0.25)
    ad_surge = budget_over or cost_ratio_surge

    drop_note = _format_drop_note(largest_drop, ref_pair.prev.cum_apps)
    ad_missing_note = (
        f"（※広告欠損：今期 {ref_pair.cur.ad_missing_days} 日／前回 {ref_pair.prev.ad_missing_days} 日のため前回比の広告費増減判定は保留）"
        if has_ad_missing
        else ""
    )

    # 判定優先度: 1. 申込実数&達成率大幅ビハインド -> 2. 広告費急膨張/予算超過 -> 3. やや遅れ -> 4. 順調
    if diff_apps < 0 and diff_ach <= -0.05:
        headline = (
            f"🔴 {label_prefix}：{scope_tag}で実申込・達成率とも前回を下回っています"
            f"（{diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
        )
        sess_diff_txt = (
            "算出不可" if common_snap.diff_sessions is None else f"{common_snap.diff_sessions:+,} 件"
        )
        ad_diff_txt = (
            "算出不可" if common_snap.diff_ad_cost is None else f"¥{common_snap.diff_ad_cost:+,}"
        )
        detail = (
            f"{drop_note}"
            f"{scope_tag}のセッション差 {sess_diff_txt}・広告費差 {ad_diff_txt}。{final_note}{ad_missing_note}"
            "下の「2. いつ差がついたか」「3. 要因切り分け」で原因を確認してください。"
        )
        return ("danger", headline, detail)

    if ad_surge:
        lvl, hl, det = _format_ad_surge_conclusion(
            label_prefix=label_prefix,
            scope_tag=scope_tag,
            cur=cur,
            prev=prev,
            ref_pair=ref_pair,
            diff_apps=diff_apps,
            diff_ach=diff_ach,
            has_ad_missing=has_ad_missing,
            budget_over=budget_over,
            ad_missing_note=ad_missing_note,
        )
        return (lvl, hl, f"{det}{final_note}")

    if diff_ach <= -0.03 or diff_apps < 0:
        headline = (
            f"🟡 {label_prefix}：{scope_tag}で前回ペースをやや下回っています"
            f"（実申込 {diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
        )
        detail = (
            f"{drop_note}{final_note}{ad_missing_note}"
            "下の累積差グラフと要因切り分けで、集客量・申込率・広告費のどこに差があるか確認してください。"
        )
        return ("warning", headline, detail)

    headline = (
        f"🟢 {label_prefix}：{scope_tag}で前回並み〜前回を上回るペースです"
        f"（実申込 {diff_apps:+,} 件 ／ 達成率 {diff_ach * 100:+.1f}pt）"
    )
    detail = (
        f"{scope_tag}の比較で大きな悪化サインはありません。{final_note}{ad_missing_note}"
        "目標引上げや広告費の推移とあわせて下の各セクションをご確認ください。"
    )
    return ("ok", headline, detail)


def _evaluate_cross_course_conclusion(
    cur_series: TermElapsedSeries,
    cross_ref: CrossCourseReferenceResult,
) -> tuple[str, str, str]:
    """前回回なし講座の他講座標準進捗カーブ比較に対する結論サマリーを生成する。"""
    if cur_series.apps_no_data or cur_series.apps_missing_days > 0 or cross_ref.cur_achievement_rate is None:
        return (
            "info",
            f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし（申込データ未取得・欠損あり）",
            "申込実績の欠損があるため標準進捗カーブとの自動判定は行っていません。",
        )

    diff_pt = cross_ref.diff_from_median_pt or 0.0
    n_ref = len(cross_ref.reference_term_ids)
    early_txt = ""
    if cross_ref.early_day10_ach is not None and cross_ref.early_day10_ref is not None:
        early_diff = cross_ref.early_day10_ach - cross_ref.early_day10_ref
        if early_diff <= -0.04:
            early_txt = f"Day 10 時点で既に {cross_ref.early_day10_ach * 100:.1f}%（標準ペース {cross_ref.early_day10_ref * 100:.1f}%）と初動から出遅れています。"

    if cur_series.term_state != "募集中":
        return (
            "info",
            (
                f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回募集データはありません"
                f"（最終達成率 {cross_ref.cur_achievement_rate * 100:.1f}%）"
            ),
            (
                f"参考として、完了済み他講座 {n_ref} 回の最終100%正規化・標準進捗カーブ S(p)【参考基準：他講座】と"
                "経過割合を揃えて表示しています。"
            ),
        )

    pace_ratio = (
        cross_ref.cur_achievement_rate / cross_ref.ref_median_rate
        if (cross_ref.ref_median_rate is not None and cross_ref.ref_median_rate > 0)
        else None
    )
    pace_status = classify_pace_status(pace_ratio)
    if pace_status == STATUS_DELAYED:
        level = "danger"
        headline = (
            f"🔴 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
            f"（標準ペース比 {diff_pt * 100:+.1f}pt の大幅遅れ）"
        )
    elif pace_status == STATUS_WARNING:
        level = "warning"
        headline = (
            f"🟡 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
            f"（標準ペース比 {diff_pt * 100:+.1f}pt・要注意）"
        )
    elif pace_status == STATUS_ON_TRACK:
        level = "ok"
        headline = (
            f"🟢 {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
            f"（標準ペース比 {diff_pt * 100:+.1f}pt・順調ペース）"
        )
    else:
        level = "info"
        headline = (
            f"⬜ {cur_series.course_name}（{cur_series.term_id}）：同一講座の前回データなし"
            "（標準ペース基準が 0% 以下のため判定不可）"
        )
    detail = (
        f"同一講座の過去回が無いため、完了済み他講座 {n_ref} 回の最終100%正規化・標準進捗カーブ S(p)【参考基準：他講座】と"
        f"経過割合を揃えて表示しています。{early_txt}（目標進捗一覧と同一基準・実申込数の他講座比較は行いません）"
    )
    return (level, headline, detail)
