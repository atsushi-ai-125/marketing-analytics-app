"""4 種類の CSV データに対するスキーマ検証・日付正規化・異常検知バリデータ。

ルール（AGENTS.md 9 / docs/metrics_and_policy.md）に従い、欠損・異常値は勝手に補完せず、
エラーまたは警告として必ず検知・報告する。
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.analytics.constants import (
    DATASET_ADS_DAILY,
    DATASET_APPLICATIONS_DAILY,
    DATASET_COURSE_MASTER,
    DATASET_GA4_DAILY,
    PLATFORM_TO_CHANNEL,
)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    DATASET_COURSE_MASTER: (
        "course_id",
        "course_name",
        "landing_page",
        "term_id",
        "term_name",
        "recruitment_start",
        "recruitment_end",
        "course_start",
        "target_applications",
        "ad_budget_jpy",
    ),
    DATASET_GA4_DAILY: (
        "date",
        "landingPage",
        "sessionDefaultChannelGroup",
        "sessions",
        "totalUsers",
        "newUsers",
        "engagedSessions",
        "keyEvents_form_start",
        "keyEvents_application_submit",
    ),
    DATASET_ADS_DAILY: (
        "date",
        "platform",
        "campaign_name",
        "course_id",
        "term_id",
        "impressions",
        "clicks",
        "cost_jpy",
        "platform_conversions",
    ),
    DATASET_APPLICATIONS_DAILY: (
        "date",
        "course_id",
        "term_id",
        "applications",
    ),
}

FILENAME_HINTS: dict[str, str] = {
    "course_master": DATASET_COURSE_MASTER,
    "ga4": DATASET_GA4_DAILY,
    "ads": DATASET_ADS_DAILY,
    "application": DATASET_APPLICATIONS_DAILY,
}

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan"}
RE_YYYYMMDD = re.compile(r"^\d{8}$")
RE_YYYY_MM_DD = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RE_INT = re.compile(r"^-?\d+$")
SQLITE_INT64_MAX = (1 << 63) - 1


@dataclass
class ValidationResult:
    """単一 CSV の検証・正規化結果。"""

    dataset_type: str | None
    file_name: str
    is_valid: bool
    normalized_df: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)


def read_raw_csv(source: Path | str | bytes | BinaryIO) -> pd.DataFrame:
    """CSV を全列文字列・欠損自動変換なしで読み込む（UTF-8 / UTF-8 BOM 対応）。"""
    if isinstance(source, (Path, str)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"文字コードが UTF-8 ではありません: {exc}") from exc

    if not text.strip():
        raise ValueError("CSV ファイルが空です。")

    # 行単位の列数一致と、空白除去後の重複ヘッダーを事前に厳密検証する
    reader = csv.reader(io.StringIO(text))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise ValueError("CSV ファイルにヘッダー行がありません。") from exc

    stripped_header = [str(c).strip() for c in raw_header]
    expected_cols = len(stripped_header)
    if expected_cols == 0:
        raise ValueError("CSV ファイルのヘッダーが空です。")

    seen_cols: set[str] = set()
    dup_cols: list[str] = []
    for col in stripped_header:
        if col in seen_cols and col not in dup_cols:
            dup_cols.append(col)
        seen_cols.add(col)
    if dup_cols:
        raise ValueError(
            f"CSV ヘッダーに重複する列名があります（前後空白除去後）: {dup_cols}"
        )

    bad_width_rows: list[str] = []
    for row_num, row in enumerate(reader, start=2):
        # 末尾の完全空行は pandas と同じく無視する
        if not row or (len(row) == 1 and row[0].strip() == ""):
            continue
        if len(row) != expected_cols:
            bad_width_rows.append(f"行{row_num}({len(row)}列)")
    if bad_width_rows:
        raise ValueError(
            f"CSV の列数がヘッダー（{expected_cols} 列）と一致しない行が {len(bad_width_rows)} 件あります"
            f"（例: {', '.join(bad_width_rows[:5])}）。"
        )

    df = pd.read_csv(
        io.StringIO(text),
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        index_col=False,
    )
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_dataset_type(columns: list[str], file_name: str = "") -> str | None:
    """ヘッダー列名（優先）およびファイル名ヒントから 4 種類のデータ種別を判定する。"""
    col_set = set(columns)
    for ds_type, req_cols in REQUIRED_COLUMNS.items():
        if set(req_cols).issubset(col_set):
            return ds_type

    # 列欠損がある不正ファイルでも適切な種別で詳細エラーを出せるようファイル名・部分一致で補完
    lower_name = Path(file_name).name.lower()
    for hint, ds_type in FILENAME_HINTS.items():
        if hint in lower_name:
            return ds_type

    best_type: str | None = None
    best_overlap = 0
    for ds_type, req_cols in REQUIRED_COLUMNS.items():
        overlap = len(col_set.intersection(req_cols))
        if overlap > best_overlap and overlap >= 3:
            best_overlap = overlap
            best_type = ds_type
    return best_type


def _check_null_cells(df: pd.DataFrame, cols: tuple[str, ...]) -> list[str]:
    errors: list[str] = []
    for col in cols:
        series = df[col].astype(str).str.strip()
        bad_mask = series.str.lower().isin(NULL_TOKENS)
        if bad_mask.any():
            bad_rows = [int(i) + 2 for i in df.index[bad_mask][:5]]
            errors.append(
                f"列 '{col}' に欠損・空値があります（{int(bad_mask.sum())} 件、例: 行 {bad_rows}）。"
                "欠損値は自動補完しません。"
            )
    return errors


def _parse_strict_date(
    series: pd.Series,
    col_name: str,
    allow_yyyymmdd: bool,
) -> tuple[list[str], list[str], int]:
    """日付列を検証・正規化する。戻り値: (正規化済み日付リスト, エラー一覧, YYYYMMDD変換件数)。"""
    normalized: list[str] = []
    errors: list[str] = []
    yyyymmdd_count = 0
    bad_examples: list[str] = []

    for idx, raw in enumerate(series.astype(str).str.strip()):
        row_num = idx + 2
        if allow_yyyymmdd and RE_YYYYMMDD.match(raw):
            try:
                dt = datetime.strptime(raw, "%Y%m%d")
                normalized.append(dt.strftime("%Y-%m-%d"))
                yyyymmdd_count += 1
            except ValueError:
                bad_examples.append(f"行{row_num}='{raw}'")
                normalized.append("")
        elif RE_YYYY_MM_DD.match(raw):
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d")
                normalized.append(dt.strftime("%Y-%m-%d"))
            except ValueError:
                bad_examples.append(f"行{row_num}='{raw}'")
                normalized.append("")
        else:
            bad_examples.append(f"行{row_num}='{raw}'")
            normalized.append("")

    if bad_examples:
        expected = "YYYYMMDD または YYYY-MM-DD" if allow_yyyymmdd else "YYYY-MM-DD"
        errors.append(
            f"列 '{col_name}' に不正な日付書式または存在しない日付が {len(bad_examples)} 件あります"
            f"（期待書式: {expected}、例: {', '.join(bad_examples[:5])}）。"
        )
    return normalized, errors, yyyymmdd_count


def _parse_non_negative_int(
    series: pd.Series,
    col_name: str,
    min_value: int = 0,
) -> tuple[list[int], list[str]]:
    """整数列（非負または正の整数）を厳密検証して変換する。"""
    parsed: list[int] = []
    bad_examples: list[str] = []
    for idx, raw in enumerate(series.astype(str).str.strip()):
        row_num = idx + 2
        if not RE_INT.match(raw):
            bad_examples.append(f"行{row_num}='{raw}'")
            parsed.append(0)
            continue
        val = int(raw)
        if val < min_value or val > SQLITE_INT64_MAX:
            bad_examples.append(f"行{row_num}={val}")
            parsed.append(0)
            continue
        parsed.append(val)

    errors: list[str] = []
    if bad_examples:
        cond = (
            f"1 以上 {SQLITE_INT64_MAX:,} 以下の整数"
            if min_value == 1
            else f"0 以上 {SQLITE_INT64_MAX:,} 以下の整数"
        )
        errors.append(
            f"列 '{col_name}' に不正な数値が {len(bad_examples)} 件あります"
            f"（期待: {cond}、例: {', '.join(bad_examples[:5])}）。"
        )
    return parsed, errors


def _check_duplicate_keys(df: pd.DataFrame, key_cols: list[str]) -> list[str]:
    dup_mask = df.duplicated(subset=key_cols, keep=False)
    if not dup_mask.any():
        return []
    dup_rows = df.loc[dup_mask, key_cols].drop_duplicates()
    sample_keys = [
        tuple(row) for row in dup_rows.head(5).itertuples(index=False, name=None)
    ]
    return [
        f"ファイル内で論理主キー {tuple(key_cols)} が重複しています"
        f"（重複キー数: {len(dup_rows)}、例: {sample_keys}）。"
    ]


def validate_course_master_frame(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """course_master の DataFrame に対して型・日付・数値範囲・期間順序・重複を共通検証する。"""
    errors: list[str] = []
    warnings: list[str] = []
    norm = pd.DataFrame()
    for str_col in ("course_id", "course_name", "landing_page", "term_id", "term_name"):
        norm[str_col] = raw_df[str_col].astype(str).str.strip()

    for date_col in ("recruitment_start", "recruitment_end", "course_start"):
        parsed_dates, d_errs, _ = _parse_strict_date(
            raw_df[date_col], date_col, allow_yyyymmdd=False
        )
        errors.extend(d_errs)
        norm[date_col] = parsed_dates

    target_vals, t_errs = _parse_non_negative_int(
        raw_df["target_applications"], "target_applications", min_value=1
    )
    budget_vals, b_errs = _parse_non_negative_int(
        raw_df["ad_budget_jpy"], "ad_budget_jpy", min_value=0
    )
    errors.extend(t_errs)
    errors.extend(b_errs)
    norm["target_applications"] = target_vals
    norm["ad_budget_jpy"] = budget_vals

    if not errors:
        errors.extend(_check_duplicate_keys(norm, ["term_id"]))
        bad_period = norm[norm["recruitment_start"] > norm["recruitment_end"]]
        if not bad_period.empty:
            errors.append(
                f"募集開始日が募集終了日より後になっている行があります: {bad_period['term_id'].tolist()}"
            )
        bad_start = norm[norm["recruitment_start"] > norm["course_start"]]
        if not bad_start.empty:
            errors.append(
                f"募集開始日が開講日より後になっている行があります: {bad_start['term_id'].tolist()}"
            )
        # 同一 LP での募集期間重複チェック（CSV 取り込みでは警告）
        for lp, grp in norm.groupby("landing_page"):
            ordered = grp.sort_values("recruitment_start").reset_index(drop=True)
            for i in range(len(ordered) - 1):
                cur = ordered.iloc[i]
                nxt = ordered.iloc[i + 1]
                if cur["recruitment_end"] >= nxt["recruitment_start"]:
                    warnings.append(
                        f"同一 LP ({lp}) で募集期間が重複しています: "
                        f"{cur['term_id']} ({cur['recruitment_start']}〜{cur['recruitment_end']}) と "
                        f"{nxt['term_id']} ({nxt['recruitment_start']}〜{nxt['recruitment_end']})"
                    )

    return norm, errors, warnings


def validate_course_master_record(
    record: dict[str, object],
) -> tuple[dict[str, object] | None, list[str]]:
    """単一 course_master レコードを CSV 取り込みと同一基準で検証・正規化する（R-2 共用）。"""
    req_cols = REQUIRED_COLUMNS[DATASET_COURSE_MASTER]
    missing = [c for c in req_cols if c not in record]
    if missing:
        return None, [f"必須項目が不足しています: {missing}"]

    raw_row = {
        col: "" if record.get(col) is None else str(record.get(col))
        for col in req_cols
    }
    raw_df = pd.DataFrame([raw_row])
    null_errors = _check_null_cells(raw_df, req_cols)
    if null_errors:
        return None, null_errors

    norm_df, errors, _ = validate_course_master_frame(raw_df)
    if errors:
        return None, errors

    row = norm_df.iloc[0]
    normalized = {
        "course_id": str(row["course_id"]),
        "course_name": str(row["course_name"]),
        "landing_page": str(row["landing_page"]),
        "term_id": str(row["term_id"]),
        "term_name": str(row["term_name"]),
        "recruitment_start": str(row["recruitment_start"]),
        "recruitment_end": str(row["recruitment_end"]),
        "course_start": str(row["course_start"]),
        "target_applications": int(row["target_applications"]),
        "ad_budget_jpy": int(row["ad_budget_jpy"]),
    }
    return normalized, []


def validate_csv(
    source: Path | str | bytes | BinaryIO,
    file_name: str = "",
    dataset_type: str | None = None,
) -> ValidationResult:
    """CSV を読み込み、4 種の仕様に従って検証・正規化する。"""
    resolved_name = file_name or (Path(source).name if isinstance(source, (Path, str)) else "uploaded.csv")
    try:
        raw_df = read_raw_csv(source)
    except Exception as exc:
        return ValidationResult(
            dataset_type=dataset_type,
            file_name=resolved_name,
            is_valid=False,
            errors=[f"CSV 読み込みエラー: {exc}"],
        )

    detected = dataset_type or detect_dataset_type(list(raw_df.columns), resolved_name)
    if detected not in REQUIRED_COLUMNS:
        return ValidationResult(
            dataset_type=None,
            file_name=resolved_name,
            is_valid=False,
            errors=[
                "データ種別（course_master / ga4_daily / ads_daily / applications_daily）を判別できませんでした。"
                f" 検出列: {list(raw_df.columns)}"
            ],
        )

    req_cols = REQUIRED_COLUMNS[detected]
    missing_cols = [c for c in req_cols if c not in raw_df.columns]
    if missing_cols:
        return ValidationResult(
            dataset_type=detected,
            file_name=resolved_name,
            is_valid=False,
            errors=[f"必須列が不足しています: {missing_cols}"],
        )

    if len(raw_df) == 0:
        return ValidationResult(
            dataset_type=detected,
            file_name=resolved_name,
            is_valid=False,
            errors=["データ行が 0 件です。"],
        )

    errors: list[str] = []
    warnings: list[str] = []
    notices: list[str] = []

    errors.extend(_check_null_cells(raw_df, req_cols))
    if errors:
        return ValidationResult(
            dataset_type=detected,
            file_name=resolved_name,
            is_valid=False,
            errors=errors,
        )

    if detected == DATASET_COURSE_MASTER:
        norm, cm_errs, cm_warns = validate_course_master_frame(raw_df)
        errors.extend(cm_errs)
        warnings.extend(cm_warns)

    elif detected == DATASET_GA4_DAILY:
        norm = pd.DataFrame()
        parsed_dates, d_errs, yyyymmdd_cnt = _parse_strict_date(
            raw_df["date"], "date", allow_yyyymmdd=True
        )
        errors.extend(d_errs)
        norm["date"] = parsed_dates
        if yyyymmdd_cnt > 0:
            notices.append(
                f"GA4 の日付書式 (YYYYMMDD) {yyyymmdd_cnt:,} 件を YYYY-MM-DD へ自動正規化しました。"
            )

        norm["landing_page"] = raw_df["landingPage"].astype(str).str.strip()
        norm["channel_group"] = raw_df["sessionDefaultChannelGroup"].astype(str).str.strip()

        int_map = {
            "sessions": "sessions",
            "totalUsers": "total_users",
            "newUsers": "new_users",
            "engagedSessions": "engaged_sessions",
            "keyEvents_form_start": "form_start",
            "keyEvents_application_submit": "application_submit",
        }
        for src_col, dst_col in int_map.items():
            vals, i_errs = _parse_non_negative_int(raw_df[src_col], src_col, min_value=0)
            errors.extend(i_errs)
            norm[dst_col] = vals

        if not errors:
            errors.extend(_check_duplicate_keys(norm, ["date", "landing_page", "channel_group"]))
            # 行内整合性チェック（警告）
            checks = [
                (norm["engaged_sessions"] > norm["sessions"], "engagedSessions > sessions"),
                (norm["total_users"] > norm["sessions"], "totalUsers > sessions"),
                (norm["new_users"] > norm["total_users"], "newUsers > totalUsers"),
                (norm["form_start"] > norm["sessions"], "keyEvents_form_start > sessions"),
                (
                    norm["application_submit"] > norm["form_start"],
                    "keyEvents_application_submit > keyEvents_form_start",
                ),
            ]
            for mask, label in checks:
                cnt = int(mask.sum())
                if cnt > 0:
                    warnings.append(f"GA4 行内整合性の異常を検知 ({label}): {cnt} 件")

            zero_users = int((norm["total_users"] == 0).sum())
            if zero_users > 0:
                notices.append(
                    f"totalUsers = 0 の行が {zero_users:,} 件あります（CVR は sessions 分母のため影響なし）。"
                )

    elif detected == DATASET_ADS_DAILY:
        norm = pd.DataFrame()
        parsed_dates, d_errs, _ = _parse_strict_date(
            raw_df["date"], "date", allow_yyyymmdd=False
        )
        errors.extend(d_errs)
        norm["date"] = parsed_dates
        for str_col in ("platform", "campaign_name", "course_id", "term_id"):
            norm[str_col] = raw_df[str_col].astype(str).str.strip()

        for int_col in ("impressions", "clicks", "cost_jpy", "platform_conversions"):
            vals, i_errs = _parse_non_negative_int(raw_df[int_col], int_col, min_value=0)
            errors.extend(i_errs)
            norm[int_col] = vals

        if not errors:
            errors.extend(_check_duplicate_keys(norm, ["date", "platform", "campaign_name"]))
            unknown_platforms = sorted(set(norm["platform"]) - set(PLATFORM_TO_CHANNEL))
            if unknown_platforms:
                warnings.append(
                    f"チャネル対応表に未登録の広告媒体があります: {unknown_platforms}"
                )
            if (norm["clicks"] > norm["impressions"]).any():
                warnings.append(
                    f"clicks > impressions の行が {int((norm['clicks'] > norm['impressions']).sum())} 件あります。"
                )
            if (norm["platform_conversions"] > norm["clicks"]).any():
                warnings.append(
                    f"platform_conversions > clicks の行が "
                    f"{int((norm['platform_conversions'] > norm['clicks']).sum())} 件あります。"
                )
            zero_cv = int((norm["platform_conversions"] == 0).sum())
            if zero_cv > 0:
                notices.append(
                    f"platform_conversions = 0 の行が {zero_cv:,} 件あります（日次媒体 CPA は算出不可（—）表示）。"
                )

    else:  # DATASET_APPLICATIONS_DAILY
        norm = pd.DataFrame()
        parsed_dates, d_errs, _ = _parse_strict_date(
            raw_df["date"], "date", allow_yyyymmdd=False
        )
        errors.extend(d_errs)
        norm["date"] = parsed_dates
        norm["course_id"] = raw_df["course_id"].astype(str).str.strip()
        norm["term_id"] = raw_df["term_id"].astype(str).str.strip()
        vals, i_errs = _parse_non_negative_int(raw_df["applications"], "applications", min_value=0)
        errors.extend(i_errs)
        norm["applications"] = vals

        if not errors:
            errors.extend(_check_duplicate_keys(norm, ["date", "course_id", "term_id"]))

    if errors:
        return ValidationResult(
            dataset_type=detected,
            file_name=resolved_name,
            is_valid=False,
            errors=errors,
            warnings=warnings,
            notices=notices,
        )

    return ValidationResult(
        dataset_type=detected,
        file_name=resolved_name,
        is_valid=True,
        normalized_df=norm,
        warnings=warnings,
        notices=notices,
    )
