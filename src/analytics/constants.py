"""指標定義・チャネル対応・しきい値・表示ラベルの共通定数。

docs/metrics_and_policy.md および docs/architecture.md の合意仕様を単一ソースとして管理する。
"""

from __future__ import annotations

# データセット種別
DATASET_COURSE_MASTER = "course_master"
DATASET_GA4_DAILY = "ga4_daily"
DATASET_ADS_DAILY = "ads_daily"
DATASET_APPLICATIONS_DAILY = "applications_daily"
DATASET_CROSS_CHECK = "cross_check"
DATASET_MASTER_EDIT = "master_edit"

DATASET_LABELS: dict[str, str] = {
    DATASET_GA4_DAILY: "① 流入・キーイベント GA4",
    DATASET_ADS_DAILY: "② 広告実績",
    DATASET_APPLICATIONS_DAILY: "③ 申込実績",
    DATASET_COURSE_MASTER: "④ 講座目標マスタ",
    DATASET_CROSS_CHECK: "横断検証（整合性・欠損）",
    DATASET_MASTER_EDIT: "講座・目標管理（画面編集）",
}

# 画面表示用の並び順（①→②→③→④）
DATASET_DISPLAY_ORDER: tuple[str, ...] = (
    DATASET_GA4_DAILY,
    DATASET_ADS_DAILY,
    DATASET_APPLICATIONS_DAILY,
    DATASET_COURSE_MASTER,
)

# 同時取り込み時の優先順位（マスタを必ず先頭に処理する）
INGESTION_ORDER: tuple[str, ...] = (
    DATASET_COURSE_MASTER,
    DATASET_APPLICATIONS_DAILY,
    DATASET_ADS_DAILY,
    DATASET_GA4_DAILY,
)

# 広告媒体 → GA4 有料チャネル対応表
PLATFORM_TO_CHANNEL: dict[str, str] = {
    "Google広告": "Paid Search",
    "Meta広告": "Paid Social",
    "X広告": "Paid Social",
}

PAID_CHANNELS: tuple[str, ...] = ("Paid Search", "Paid Social")
NON_PAID_CHANNELS: tuple[str, ...] = (
    "Organic Search",
    "Organic Social",
    "Direct",
    "Referral",
    "Unassigned",
)
ALL_KNOWN_CHANNELS: tuple[str, ...] = (
    "Organic Search",
    "Paid Search",
    "Organic Social",
    "Paid Social",
    "Direct",
    "Referral",
    "Unassigned",
)

# 浮動小数点境界比較の許容誤差
FLOAT_CMP_TOL: float = 1e-9

# 目標進捗ペース判定しきい値（過去実績 U 字カーブ基準 S(p) に対する達成率比 R = A / S(p)）
PACE_DELAY_THRESHOLD: float = 0.90
PACE_WARNING_THRESHOLD: float = 0.95

# 進捗ステータス定義
STATUS_DELAYED = "遅れ"
STATUS_WARNING = "要注意"
STATUS_ON_TRACK = "順調"
STATUS_INDETERMINATE = "判定不可"
STATUS_NO_DATA = "データ未取得"
STATUS_NOT_STARTED = "募集前"
STATUS_ACHIEVED = "終了（達成）"
STATUS_MISSED = "終了（未達）"

STATUS_PRIORITY: dict[str, int] = {
    STATUS_DELAYED: 0,
    STATUS_WARNING: 1,
    STATUS_ON_TRACK: 2,
    STATUS_INDETERMINATE: 3,
    STATUS_NO_DATA: 4,
    STATUS_NOT_STARTED: 5,
    STATUS_MISSED: 6,
    STATUS_ACHIEVED: 7,
}

# 数値区分バッジ（実測値・GA4計測値・媒体計測値・参考基準の混同を防止）
BADGE_ACTUAL = "【申込システム実測】"
BADGE_GA4 = "【GA4計測値】"
BADGE_ACTUAL_X_GA4 = "【実測×GA4複合】"
BADGE_AD_ACTUAL = "【広告実測】"
BADGE_CPA_GA4 = "【実測広告費÷GA4計測】"
BADGE_CPA_PLATFORM = "【実測広告費÷媒体計測】"
BADGE_REFERENCE_CURVE = "【参考基準：過去実績カーブ】"
BADGE_REFERENCE_LINEAR = "【参考基準：線形ペース（暫定）】"
BADGE_MEASUREMENT_RATE = "【参考：GA4計測率】"
BADGE_ESTIMATE = "【推定値】"
BADGE_VERIFICATION = "【検証結果】"
BADGE_REFERENCE_BENCHMARK = "【参考基準：過去募集回】"
BADGE_REFERENCE_CROSS_COURSE = "【参考基準：他講座】"

# R-1 ファネル分析しきい値（Opus クロスレビュー合意・2026-12-06 / プロダクトレビュー調整・2026-12-12）
FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT: float = 0.02  # ±2.0pt 未満は「同水準」扱い
FUNNEL_MIN_DENOMINATOR_POINT: int = 10  # 時系列ポイントの低母数ノイズ警告しきい値
FUNNEL_MIN_BENCHMARK_DENOMINATOR: int = 30  # ベンチマーク比較の最低母数
FUNNEL_VOLUME_CRITICAL_THRESHOLD: float = 0.70  # 入口ボリューム充足率 70% 未満は大幅不足（🔴）
FUNNEL_VOLUME_WARNING_THRESHOLD: float = 0.95  # 入口ボリューム充足率 70〜95% 未満はやや不足（🟡）

# R-3 前回募集比較の軸・指標定数
COMPARE_AXIS_DAYS = "elapsed_days"
COMPARE_AXIS_RATIO = "elapsed_ratio"
COMPARE_AXIS_LABELS: dict[str, str] = {
    COMPARE_AXIS_DAYS: "経過日数（Day 1〜N）",
    COMPARE_AXIS_RATIO: "経過割合（0%〜100%）",
}

COMPARE_METRIC_APPS = "applications"
COMPARE_METRIC_ACHIEVEMENT = "achievement_rate"
COMPARE_METRIC_LABELS: dict[str, str] = {
    COMPARE_METRIC_APPS: "累積申込数（件）",
    COMPARE_METRIC_ACHIEVEMENT: "目標達成率（%）",
}

# 欠損・算出不可・対象外の共通表記
LABEL_MISSING = "欠損（—）"
LABEL_NOT_CALCULABLE = "算出不可（—）"
LABEL_NOT_APPLICABLE = "対象外（—）"

# グラフ配色マップ（全グラフ共通でチャネル・媒体の色を固定）
# 有料チャネル＝暖色系、自然流入＝寒色系、Unassigned＝控えめなグレー
CHANNEL_COLOR_MAP: dict[str, str] = {
    "Paid Search": "#ea580c",
    "Paid Social": "#db2777",
    "Organic Search": "#1d4ed8",
    "Organic Social": "#0d9488",
    "Direct": "#4f46e5",
    "Referral": "#0284c7",
    "Unassigned": "#94a3b8",
}

PLATFORM_COLOR_MAP: dict[str, str] = {
    "Google広告": "#ea580c",
    "Meta広告": "#db2777",
    "X広告": "#7c3aed",
}

# 画面 2 共通の集計粒度モード（M-2 可視化再設計・2026-12-05 合意）
GRANULARITY_ROLLING_7D = "rolling_7d"
GRANULARITY_WEEKLY = "weekly"
GRANULARITY_DAILY = "daily"

GRANULARITY_LABELS: dict[str, str] = {
    GRANULARITY_ROLLING_7D: "7 日ローリング合算（推奨）",
    GRANULARITY_WEEKLY: "週次集計",
    GRANULARITY_DAILY: "日次（詳細）",
}

GRANULARITY_OPTIONS: tuple[str, ...] = (
    GRANULARITY_ROLLING_7D,
    GRANULARITY_WEEKLY,
    GRANULARITY_DAILY,
)
