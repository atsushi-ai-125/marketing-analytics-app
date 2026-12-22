"""O-2 前週比（wow_7d / overall_wow_7d）のデータモデルとウィンドウ算出。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from src.insights.models import FACT_STATUS_SUSPENDED


def parse_ymd(val: str) -> date:
    """YYYY-MM-DD 文字列を date へ変換する。"""
    return datetime.strptime(str(val), "%Y-%m-%d").date()


def date_range_set(start: date, end: date) -> set[str]:
    """start〜end（両端含む）の暦日文字列集合を返す。"""
    days = (end - start).days + 1
    return {(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)}


@dataclass(frozen=True)
class WoWWindow:
    """前週比（直近 7 日 vs 直前 7 日）の暦日ウィンドウ情報。"""

    eff_end: str
    recent_start: str
    recent_end: str
    prev_start: str
    prev_end: str
    recent_dates: frozenset[str]
    prev_dates: frozenset[str]
    has_full_14d: bool
    insufficient_reason: str | None = None

    @property
    def all_14_dates(self) -> frozenset[str]:
        return self.recent_dates | self.prev_dates


@dataclass(frozen=True)
class ScalarWoWMetric:
    """件数・広告費・CPA などスカラー指標の 7 日前週比結果。"""

    status: str  # "ok" | "suspended" | "not_applicable"
    comparable_raw: bool
    recent_value: float | None = None
    prev_value: float | None = None
    diff: float | None = None
    change_pct: float | None = None
    days_available: int = 0
    suspended_reason: str | None = None


@dataclass(frozen=True)
class RateWoWMetric:
    """CVR など割合指標の 7 日合算前週比（ポイント差のみ）。"""

    status: str  # "ok" | "suspended"
    recent_rate: float | None = None
    prev_rate: float | None = None
    diff_pt: float | None = None
    recent_numerator: int = 0
    recent_denominator: int = 0
    prev_numerator: int = 0
    prev_denominator: int = 0
    suspended_reason: str | None = None


@dataclass(frozen=True)
class Ga4OverallWoW:
    """講座別 GA4 全体の 7 日前週比（セッション＋3 段階 CVR）。"""

    status: str  # "ok" | "suspended"
    comparable_raw: bool
    days_available: int = 0
    recent_sessions: int = 0
    prev_sessions: int = 0
    recent_form_start: int = 0
    prev_form_start: int = 0
    recent_submit: int = 0
    prev_submit: int = 0
    sessions: ScalarWoWMetric = ScalarWoWMetric(status=FACT_STATUS_SUSPENDED, comparable_raw=False)
    form_start_rate: RateWoWMetric = RateWoWMetric(status=FACT_STATUS_SUSPENDED)
    submit_completion_rate: RateWoWMetric = RateWoWMetric(status=FACT_STATUS_SUSPENDED)
    channel_cvr: RateWoWMetric = RateWoWMetric(status=FACT_STATUS_SUSPENDED)
    suspended_reason: str | None = None


@dataclass(frozen=True)
class ChannelWoWMetric:
    """チャネル別の 7 日前週比（非広告チャネルは CPA 対象外）。"""

    channel_group: str
    is_paid: bool
    recent_sessions: int
    prev_sessions: int
    sessions: ScalarWoWMetric
    form_start_rate: RateWoWMetric
    submit_completion_rate: RateWoWMetric
    channel_cvr: RateWoWMetric
    cpa: ScalarWoWMetric
    recent_cost_jpy: int | None = None
    prev_cost_jpy: int | None = None
    recent_paid_submit: int | None = None
    prev_paid_submit: int | None = None


@dataclass(frozen=True)
class PlatformWoWMetric:
    """広告媒体別（Google/Meta/X）の補助 CPA 7 日前週比。"""

    platform: str
    recent_cost_jpy: int
    prev_cost_jpy: int
    recent_conversions: float
    prev_conversions: float
    cpa: ScalarWoWMetric


@dataclass(frozen=True)
class AdsOverallWoW:
    """有料全体の広告費および主指標 CPA（実測広告費÷GA4本申込）の 7 日前週比。"""

    status: str  # "ok" | "suspended" | "not_applicable"
    comparable_raw: bool
    days_available: int = 0
    recent_cost_jpy: int = 0
    prev_cost_jpy: int = 0
    recent_paid_submit: int = 0
    prev_paid_submit: int = 0
    cost: ScalarWoWMetric = ScalarWoWMetric(status=FACT_STATUS_SUSPENDED, comparable_raw=False)
    paid_cpa: ScalarWoWMetric = ScalarWoWMetric(status=FACT_STATUS_SUSPENDED, comparable_raw=False)
    suspended_reason: str | None = None


@dataclass(frozen=True)
class TermWoWResult:
    """単一募集回の前週比（wow_7d）一式。"""

    term_id: str
    course_name: str
    window: WoWWindow
    apps: ScalarWoWMetric
    ga4_overall: Ga4OverallWoW
    ads_overall: AdsOverallWoW
    channels: tuple[ChannelWoWMetric, ...]
    platforms: tuple[PlatformWoWMetric, ...]


@dataclass(frozen=True)
class ExcludedTermInfo:
    """全体前週比（同一募集回集合）から除外された講座と理由。"""

    term_id: str
    course_name: str
    reason: str


@dataclass(frozen=True)
class OverallWoWGroup:
    """全体前週比（overall_wow_7d）の 1 指標グループ（対象・除外講座の明示付き）。"""

    included_term_ids: tuple[str, ...]
    excluded_terms: tuple[ExcludedTermInfo, ...]
    window: WoWWindow | None
    metric: ScalarWoWMetric
    extra_rates: dict[str, RateWoWMetric]


@dataclass(frozen=True)
class OverallWoWResult:
    """募集中講座全体の同一募集回集合による前週比（overall_wow_7d）一式。"""

    active_term_count: int
    apps: OverallWoWGroup
    ga4_sessions: OverallWoWGroup
    ads_cost: OverallWoWGroup
    ads_cpa: OverallWoWGroup


def resolve_wow_window(
    recruitment_start: str,
    recruitment_end: str,
    reference_date: str,
) -> WoWWindow:
    """募集期間と基準日から直近 7 日・直前 7 日の暦日ウィンドウを算出する。"""
    eff_end_str = min(str(recruitment_end), str(reference_date))
    eff_end_dt = parse_ymd(eff_end_str)
    rec_start_dt = parse_ymd(recruitment_start)

    recent_start_dt = eff_end_dt - timedelta(days=6)
    prev_end_dt = eff_end_dt - timedelta(days=7)
    prev_start_dt = eff_end_dt - timedelta(days=13)

    has_full_14d = prev_start_dt >= rec_start_dt
    reason = None if has_full_14d else "募集期間内で14日分が確保できないため比較保留"
    return WoWWindow(
        eff_end=eff_end_str,
        recent_start=recent_start_dt.strftime("%Y-%m-%d"),
        recent_end=eff_end_str,
        prev_start=prev_start_dt.strftime("%Y-%m-%d"),
        prev_end=prev_end_dt.strftime("%Y-%m-%d"),
        recent_dates=frozenset(date_range_set(recent_start_dt, eff_end_dt)),
        prev_dates=frozenset(date_range_set(prev_start_dt, prev_end_dt)),
        has_full_14d=has_full_14d,
        insufficient_reason=reason,
    )
