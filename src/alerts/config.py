"""O-1 アラート設定ファイル（TOML）の読込・バリデーション（Python 3.12 標準 tomllib 使用）。"""

from __future__ import annotations

import os
from pathlib import Path
import tomllib
from typing import Any

from src.alerts.models import (
    AlertRulesConfig,
    CpaAlertConfig,
    CvrAlertConfig,
    CvrChannelRuleConfig,
    CvrMetricRuleConfig,
    GeneralAlertConfig,
    PaceAlertConfig,
)

ALERT_CONFIG_ENV_VAR = "MARKETING_APP_ALERT_CONFIG"
DEFAULT_ALERT_CONFIG_PATH = Path("config/alert_rules.toml")


def _require_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    if key not in data:
        return default
    raw = data[key]
    if not isinstance(raw, bool):
        raise ValueError(f"設定項目 '{key}' は真偽値（true / false）である必要があります（現在値: {raw!r}）。")
    return raw


def _require_positive_int(data: dict[str, Any], key: str, default: int, *, min_value: int = 1) -> int:
    if key not in data:
        return default
    raw = data[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f"設定項目 '{key}' は {min_value} 以上の整数である必要があります（現在値: {raw!r}）。"
        )
    if raw < min_value:
        raise ValueError(f"設定項目 '{key}' は {min_value} 以上の整数である必要があります（現在値: {raw}）。")
    return raw


def _require_ratio(
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    min_value: float = 0.0,
    max_value: float | None = 1.0,
) -> float:
    if key not in data:
        return default
    raw = data[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"設定項目 '{key}' は数値である必要があります（現在値: {raw!r}）。")
    val = float(raw)
    if val < min_value or (max_value is not None and val > max_value):
        upper_txt = f"以下 {max_value}" if max_value is not None else ""
        raise ValueError(
            f"設定項目 '{key}' は {min_value} 以上{upper_txt}である必要があります（現在値: {val}）。"
        )
    return val


def _parse_cvr_metric_rule(
    section: dict[str, Any],
    defaults: CvrMetricRuleConfig,
) -> CvrMetricRuleConfig:
    crit_win = _require_positive_int(section, "critical_window_days", defaults.critical_window_days)
    crit_min_days = _require_positive_int(
        section, "critical_min_active_days", defaults.critical_min_active_days
    )
    if crit_min_days > crit_win:
        raise ValueError("critical_min_active_days は critical_window_days 以下である必要があります。")

    warn_win = _require_positive_int(section, "warning_window_days", defaults.warning_window_days)
    warn_min_days = _require_positive_int(
        section, "warning_min_active_days", defaults.warning_min_active_days
    )
    if warn_min_days > warn_win:
        raise ValueError("warning_min_active_days は warning_window_days 以下である必要があります。")

    return CvrMetricRuleConfig(
        critical_window_days=crit_win,
        critical_min_active_days=crit_min_days,
        critical_min_denominator=_require_positive_int(
            section, "critical_min_denominator", defaults.critical_min_denominator
        ),
        critical_relative_drop=_require_ratio(
            section, "critical_relative_drop", defaults.critical_relative_drop, min_value=0.01, max_value=1.0
        ),
        critical_absolute_drop_pt=_require_ratio(
            section, "critical_absolute_drop_pt", defaults.critical_absolute_drop_pt, min_value=0.0, max_value=1.0
        ),
        warning_window_days=warn_win,
        warning_min_active_days=warn_min_days,
        warning_min_denominator=_require_positive_int(
            section, "warning_min_denominator", defaults.warning_min_denominator
        ),
        warning_relative_drop=_require_ratio(
            section, "warning_relative_drop", defaults.warning_relative_drop, min_value=0.01, max_value=1.0
        ),
        warning_absolute_drop_pt=_require_ratio(
            section, "warning_absolute_drop_pt", defaults.warning_absolute_drop_pt, min_value=0.0, max_value=1.0
        ),
        sustained_warning_relative_drop=_require_ratio(
            section,
            "sustained_warning_relative_drop",
            defaults.sustained_warning_relative_drop,
            min_value=0.01,
            max_value=1.0,
        ),
        sustained_warning_absolute_drop_pt=_require_ratio(
            section,
            "sustained_warning_absolute_drop_pt",
            defaults.sustained_warning_absolute_drop_pt,
            min_value=0.0,
            max_value=1.0,
        ),
    )


def _parse_cvr_channel_rule(
    section: dict[str, Any],
    defaults: CvrChannelRuleConfig,
) -> CvrChannelRuleConfig:
    win = _require_positive_int(section, "window_days", defaults.window_days)
    min_days = _require_positive_int(section, "min_active_days", defaults.min_active_days)
    if min_days > win:
        raise ValueError("channel min_active_days は window_days 以下である必要があります。")
    return CvrChannelRuleConfig(
        enabled=_require_bool(section, "enabled", defaults.enabled),
        window_days=win,
        min_active_days=min_days,
        min_denominator=_require_positive_int(section, "min_denominator", defaults.min_denominator),
        baseline_min_denominator=_require_positive_int(
            section, "baseline_min_denominator", defaults.baseline_min_denominator
        ),
        relative_drop=_require_ratio(
            section, "relative_drop", defaults.relative_drop, min_value=0.01, max_value=1.0
        ),
        absolute_drop_pt=_require_ratio(
            section, "absolute_drop_pt", defaults.absolute_drop_pt, min_value=0.0, max_value=1.0
        ),
    )


def _build_config_from_dict(raw: dict[str, Any], source_path: str) -> AlertRulesConfig:
    default_cfg = AlertRulesConfig()

    gen_raw = dict(raw.get("general", {}))
    has_global_crit = "cooldown_days_critical" in gen_raw
    by_rule_raw = dict(gen_raw.get("cooldown_days_critical_by_rule", {}))
    # 全体 cooldown_days_critical が明示されている場合はそれを未指定ルールへ継承し、
    # 個別指定されたルールだけを上書きする（旧形式 TOML との後方互換を維持）。
    by_rule: dict[str, int] = (
        {} if has_global_crit else dict(default_cfg.general.cooldown_days_critical_by_rule)
    )
    for r_id, days_val in by_rule_raw.items():
        if isinstance(days_val, bool) or not isinstance(days_val, int) or days_val < 0:
            raise ValueError(
                f"general.cooldown_days_critical_by_rule.{r_id} は 0 以上の整数である必要があります（現在値: {days_val!r}）。"
            )
        by_rule[str(r_id)] = days_val

    resolved_global_crit = _require_positive_int(
        gen_raw, "cooldown_days_critical", default_cfg.general.cooldown_days_critical, min_value=0
    )
    default_near_cd = (
        resolved_global_crit
        if has_global_crit and "pace_near_deadline_cooldown_days" not in gen_raw
        else default_cfg.general.pace_near_deadline_cooldown_days
    )

    general = GeneralAlertConfig(
        active_terms_only=_require_bool(
            gen_raw, "active_terms_only", default_cfg.general.active_terms_only
        ),
        cooldown_days_critical=resolved_global_crit,
        cooldown_days_warning=_require_positive_int(
            gen_raw, "cooldown_days_warning", default_cfg.general.cooldown_days_warning, min_value=0
        ),
        pace_near_deadline_cooldown_days=_require_positive_int(
            gen_raw,
            "pace_near_deadline_cooldown_days",
            default_near_cd,
            min_value=0,
        ),
        cooldown_days_critical_by_rule=by_rule,
    )

    cvr_raw = dict(raw.get("cvr", {}))
    cvr_baseline_days = _require_positive_int(
        cvr_raw, "baseline_days", default_cfg.cvr.baseline_days
    )
    cvr_baseline_min = _require_positive_int(
        cvr_raw, "baseline_min_active_days", default_cfg.cvr.baseline_min_active_days
    )
    if cvr_baseline_min > cvr_baseline_days:
        raise ValueError("cvr.baseline_min_active_days は cvr.baseline_days 以下である必要があります。")
    cvr = CvrAlertConfig(
        exclude_unassigned=_require_bool(
            cvr_raw, "exclude_unassigned", default_cfg.cvr.exclude_unassigned
        ),
        baseline_days=cvr_baseline_days,
        baseline_min_active_days=cvr_baseline_min,
        sustained_min_elapsed_days=_require_positive_int(
            cvr_raw, "sustained_min_elapsed_days", default_cfg.cvr.sustained_min_elapsed_days
        ),
        completion_rate=_parse_cvr_metric_rule(
            dict(cvr_raw.get("completion_rate", {})), default_cfg.cvr.completion_rate
        ),
        form_start_rate=_parse_cvr_metric_rule(
            dict(cvr_raw.get("form_start_rate", {})), default_cfg.cvr.form_start_rate
        ),
        channel_completion_rate=_parse_cvr_channel_rule(
            dict(cvr_raw.get("channel_completion_rate", {})),
            default_cfg.cvr.channel_completion_rate,
        ),
        channel_form_start_rate=_parse_cvr_channel_rule(
            dict(cvr_raw.get("channel_form_start_rate", {})),
            default_cfg.cvr.channel_form_start_rate,
        ),
    )

    pace_raw = dict(raw.get("pace", {}))
    pace = PaceAlertConfig(
        min_elapsed_days=_require_positive_int(
            pace_raw, "min_elapsed_days", default_cfg.pace.min_elapsed_days, min_value=0
        ),
        min_elapsed_ratio=_require_ratio(
            pace_raw, "min_elapsed_ratio", default_cfg.pace.min_elapsed_ratio, min_value=0.0, max_value=1.0
        ),
        critical_pace_index=_require_ratio(
            pace_raw, "critical_pace_index", default_cfg.pace.critical_pace_index, min_value=0.01, max_value=2.0
        ),
        critical_near_deadline_days=_require_positive_int(
            pace_raw, "critical_near_deadline_days", default_cfg.pace.critical_near_deadline_days, min_value=0
        ),
        critical_near_deadline_pace_index=_require_ratio(
            pace_raw,
            "critical_near_deadline_pace_index",
            default_cfg.pace.critical_near_deadline_pace_index,
            min_value=0.01,
            max_value=2.0,
        ),
        warning_pace_index=_require_ratio(
            pace_raw, "warning_pace_index", default_cfg.pace.warning_pace_index, min_value=0.01, max_value=2.0
        ),
    )

    cpa_raw = dict(raw.get("cpa", {}))
    cpa_win = _require_positive_int(cpa_raw, "window_days", default_cfg.cpa.window_days)
    cpa_min = _require_positive_int(cpa_raw, "min_active_days", default_cfg.cpa.min_active_days)
    if cpa_min > cpa_win:
        raise ValueError("cpa.min_active_days は cpa.window_days 以下である必要があります。")
    cpa_base = _require_positive_int(cpa_raw, "baseline_days", default_cfg.cpa.baseline_days)
    cpa_base_min = _require_positive_int(
        cpa_raw, "baseline_min_active_days", default_cfg.cpa.baseline_min_active_days
    )
    if cpa_base_min > cpa_base:
        raise ValueError("cpa.baseline_min_active_days は cpa.baseline_days 以下である必要があります。")

    by_term_raw = dict(cpa_raw.get("max_cpa_jpy_by_term", {}))
    by_term: dict[str, int] = {}
    for tid, limit_val in by_term_raw.items():
        if isinstance(limit_val, bool) or not isinstance(limit_val, int) or limit_val < 0:
            raise ValueError(
                f"cpa.max_cpa_jpy_by_term.{tid} は 0 以上の整数である必要があります（現在値: {limit_val!r}）。"
            )
        if limit_val > 0:
            by_term[str(tid)] = limit_val

    cpa = CpaAlertConfig(
        window_days=cpa_win,
        min_active_days=cpa_min,
        baseline_days=cpa_base,
        baseline_min_active_days=cpa_base_min,
        spike_exclude_initial_days=_require_positive_int(
            cpa_raw, "spike_exclude_initial_days", default_cfg.cpa.spike_exclude_initial_days, min_value=0
        ),
        sustained_min_elapsed_days=_require_positive_int(
            cpa_raw, "sustained_min_elapsed_days", default_cfg.cpa.sustained_min_elapsed_days
        ),
        critical_relative_increase=_require_ratio(
            cpa_raw,
            "critical_relative_increase",
            default_cfg.cpa.critical_relative_increase,
            min_value=0.01,
            max_value=None,
        ),
        critical_min_cost_jpy=_require_positive_int(
            cpa_raw, "critical_min_cost_jpy", default_cfg.cpa.critical_min_cost_jpy, min_value=0
        ),
        critical_min_submits=_require_positive_int(
            cpa_raw, "critical_min_submits", default_cfg.cpa.critical_min_submits, min_value=1
        ),
        critical_baseline_min_submits=_require_positive_int(
            cpa_raw,
            "critical_baseline_min_submits",
            default_cfg.cpa.critical_baseline_min_submits,
            min_value=1,
        ),
        zero_cv_critical_min_cost_jpy=_require_positive_int(
            cpa_raw, "zero_cv_critical_min_cost_jpy", default_cfg.cpa.zero_cv_critical_min_cost_jpy, min_value=1
        ),
        max_cpa_min_cost_jpy=_require_positive_int(
            cpa_raw, "max_cpa_min_cost_jpy", default_cfg.cpa.max_cpa_min_cost_jpy, min_value=0
        ),
        budget_overrun_critical_ratio=_require_ratio(
            cpa_raw,
            "budget_overrun_critical_ratio",
            default_cfg.cpa.budget_overrun_critical_ratio,
            min_value=0.5,
            max_value=None,
        ),
        warning_relative_increase=_require_ratio(
            cpa_raw,
            "warning_relative_increase",
            default_cfg.cpa.warning_relative_increase,
            min_value=0.01,
            max_value=None,
        ),
        warning_min_cost_jpy=_require_positive_int(
            cpa_raw, "warning_min_cost_jpy", default_cfg.cpa.warning_min_cost_jpy, min_value=0
        ),
        warning_min_submits=_require_positive_int(
            cpa_raw, "warning_min_submits", default_cfg.cpa.warning_min_submits, min_value=1
        ),
        warning_baseline_min_submits=_require_positive_int(
            cpa_raw,
            "warning_baseline_min_submits",
            default_cfg.cpa.warning_baseline_min_submits,
            min_value=1,
        ),
        sustained_warning_relative_increase=_require_ratio(
            cpa_raw,
            "sustained_warning_relative_increase",
            default_cfg.cpa.sustained_warning_relative_increase,
            min_value=0.01,
            max_value=None,
        ),
        budget_ahead_warning_gap_pt=_require_ratio(
            cpa_raw,
            "budget_ahead_warning_gap_pt",
            default_cfg.cpa.budget_ahead_warning_gap_pt,
            min_value=0.01,
            max_value=1.0,
        ),
        budget_ahead_min_elapsed_days=_require_positive_int(
            cpa_raw, "budget_ahead_min_elapsed_days", default_cfg.cpa.budget_ahead_min_elapsed_days, min_value=0
        ),
        max_cpa_jpy_default=_require_positive_int(
            cpa_raw, "max_cpa_jpy_default", default_cfg.cpa.max_cpa_jpy_default, min_value=0
        ),
        max_cpa_jpy_by_term=by_term,
    )

    return AlertRulesConfig(
        general=general,
        cvr=cvr,
        pace=pace,
        cpa=cpa,
        source_path=source_path,
    )


def resolve_alert_config_path(config_path: Path | str | None = None) -> Path:
    """引数 → 環境変数 MARKETING_APP_ALERT_CONFIG → 既定パスの順で設定ファイルパスを解決する。"""
    if config_path is not None:
        return Path(config_path)
    env_val = os.getenv(ALERT_CONFIG_ENV_VAR)
    if env_val:
        return Path(env_val)
    return DEFAULT_ALERT_CONFIG_PATH


def load_alert_config(config_path: Path | str | None = None) -> AlertRulesConfig:
    """TOML 設定ファイルを読み込み、検証済み AlertRulesConfig を返す。

    明示パス指定時にファイルが存在しない場合は FileNotFoundError を送出する。
    既定パスかつファイル未配置の場合のみ安全なデフォルト設定へフォールバックする。
    """
    path = resolve_alert_config_path(config_path)
    if not path.exists():
        if config_path is not None or os.getenv(ALERT_CONFIG_ENV_VAR):
            raise FileNotFoundError(f"アラート設定ファイルが見つかりません: {path}")
        return AlertRulesConfig(source_path="defaults (fallback)")

    with path.open("rb") as fp:
        raw = tomllib.load(fp)
    return _build_config_from_dict(raw, source_path=str(path))
