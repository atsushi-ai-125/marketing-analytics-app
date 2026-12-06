"""4 種 CSV の一括・個別取り込み、冪等 UPSERT、およびテーブル横断の欠損・整合性検証。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Sequence

import pandas as pd

from src.analytics.constants import (
    DATASET_ADS_DAILY,
    DATASET_APPLICATIONS_DAILY,
    DATASET_COURSE_MASTER,
    DATASET_CROSS_CHECK,
    DATASET_GA4_DAILY,
    INGESTION_ORDER,
    PAID_CHANNELS,
    PLATFORM_TO_CHANNEL,
)
from src.db.repository import (
    UpsertStats,
    get_reference_date,
    load_ads_daily,
    load_applications_daily,
    load_course_master,
    load_ga4_daily,
    log_import,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.db.schema import DEFAULT_DB_PATH, init_db
from src.ingestion.validators import ValidationResult, detect_dataset_type, read_raw_csv, validate_csv

UPSERT_DISPATCH = {
    DATASET_COURSE_MASTER: upsert_course_master,
    DATASET_GA4_DAILY: upsert_ga4_daily,
    DATASET_ADS_DAILY: upsert_ads_daily,
    DATASET_APPLICATIONS_DAILY: upsert_applications_daily,
}


@dataclass
class FileImportResult:
    """1 ファイルの取り込み結果。"""

    file_name: str
    dataset_type: str | None
    success: bool
    stats: UpsertStats | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)


@dataclass
class MissingAdDay:
    """検知された広告データ欠損日レコード。"""

    term_id: str
    course_name: str
    date: str
    scope: str  # "全広告媒体" または "Paid Search" / "Paid Social"


@dataclass
class CrossTableCheckReport:
    """テーブル横断の整合性・欠損日検証レポート。"""

    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    missing_ad_days: list[MissingAdDay] = field(default_factory=list)


@dataclass
class BatchImportReport:
    """複数ファイル取り込み＋横断検証の総合レポート。"""

    file_results: list[FileImportResult] = field(default_factory=list)
    cross_checks: CrossTableCheckReport = field(default_factory=CrossTableCheckReport)

    @property
    def all_succeeded(self) -> bool:
        return bool(self.file_results) and all(r.success for r in self.file_results)


def run_post_import_checks(db_path: Path | str = DEFAULT_DB_PATH) -> CrossTableCheckReport:
    """DB 内の 4 テーブルを横断検証し、参照不整合や広告欠損日を検知する（自動補完はしない）。"""
    report = CrossTableCheckReport()
    master = load_course_master(db_path)
    ga4 = load_ga4_daily(db_path)
    ads = load_ads_daily(db_path)
    apps = load_applications_daily(db_path)
    ref_date = get_reference_date(db_path)

    if master.empty:
        if not ga4.empty or not ads.empty or not apps.empty:
            report.warnings.append(
                "講座目標マスタ (course_master) が未登録のため、募集回ごとの参照・欠損検証ができません。"
            )
        return report

    known_terms = set(master["term_id"])
    term_to_course = {
        str(r.term_id): str(r.course_id) for r in master.itertuples(index=False)
    }
    known_lps = set(master["landing_page"])

    # 1. 参照整合性チェック（(course_id, term_id) の組で照合）
    if not ads.empty:
        unknown_ads_terms = sorted(set(ads["term_id"]) - known_terms)
        if unknown_ads_terms:
            report.warnings.append(
                f"ads_daily にマスタ未登録の term_id があります: {unknown_ads_terms}"
            )
        mismatched_ads = sorted(
            {
                (str(r.course_id), str(r.term_id), term_to_course[str(r.term_id)])
                for r in ads.itertuples(index=False)
                if str(r.term_id) in term_to_course
                and str(r.course_id) != term_to_course[str(r.term_id)]
            }
        )
        if mismatched_ads:
            samples = [f"{tid}(実績:{cid} ≠ マスタ:{exp})" for cid, tid, exp in mismatched_ads[:5]]
            report.warnings.append(
                f"ads_daily にマスタの course_id と一致しない行があります（集計対象外）: {', '.join(samples)}"
            )
    if not apps.empty:
        unknown_app_terms = sorted(set(apps["term_id"]) - known_terms)
        if unknown_app_terms:
            report.warnings.append(
                f"applications_daily にマスタ未登録の term_id があります: {unknown_app_terms}"
            )
        mismatched_apps = sorted(
            {
                (str(r.course_id), str(r.term_id), term_to_course[str(r.term_id)])
                for r in apps.itertuples(index=False)
                if str(r.term_id) in term_to_course
                and str(r.course_id) != term_to_course[str(r.term_id)]
            }
        )
        if mismatched_apps:
            samples = [f"{tid}(実績:{cid} ≠ マスタ:{exp})" for cid, tid, exp in mismatched_apps[:5]]
            report.warnings.append(
                f"applications_daily にマスタの course_id と一致しない行があります（集計対象外）: {', '.join(samples)}"
            )
    if not ga4.empty:
        unknown_lps = sorted(set(ga4["landing_page"]) - known_lps)
        if unknown_lps:
            report.warnings.append(
                f"ga4_daily にマスタ未登録の landingPage があります: {unknown_lps}"
            )

    # 2. 同一 LP の募集期間重複チェック（複数回取り込み後も含めて検証）
    for lp, grp in master.groupby("landing_page"):
        ordered = grp.sort_values("recruitment_start").reset_index(drop=True)
        for i in range(len(ordered) - 1):
            cur = ordered.iloc[i]
            nxt = ordered.iloc[i + 1]
            if cur["recruitment_end"] >= nxt["recruitment_start"]:
                report.warnings.append(
                    f"同一 LP ({lp}) の募集期間が重複しています: "
                    f"{cur['term_id']} と {nxt['term_id']}"
                )

    # 3. 募集期間外レコードのチェック（ads / applications）
    term_ranges = {
        r.term_id: (r.recruitment_start, r.recruitment_end, r.course_name, r.landing_page)
        for r in master.itertuples(index=False)
    }
    if not ads.empty:
        out_ads = 0
        for r in ads.itertuples(index=False):
            if r.term_id in term_ranges:
                s, e, _, _ = term_ranges[r.term_id]
                if r.date < s or r.date > e:
                    out_ads += 1
        if out_ads > 0:
            report.warnings.append(
                f"ads_daily に募集期間外の日付レコードが {out_ads} 件あります。"
            )

    if not apps.empty:
        out_apps = 0
        for r in apps.itertuples(index=False):
            if r.term_id in term_ranges:
                s, e, _, _ = term_ranges[r.term_id]
                if r.date < s or r.date > e:
                    out_apps += 1
        if out_apps > 0:
            report.warnings.append(
                f"applications_daily に募集期間外の日付レコードが {out_apps} 件あります。"
            )

    # 4. 募集期間内の欠損日検知（広告欠損日・申込欠損日）
    if ref_date is None:
        return report

    ads_with_ch = ads.copy()
    if not ads_with_ch.empty:
        ads_with_ch["channel_group"] = ads_with_ch["platform"].map(PLATFORM_TO_CHANNEL)

    for term in master.itertuples(index=False):
        effective_end = min(term.recruitment_end, ref_date)
        if effective_end < term.recruitment_start:
            continue

        term_apps = apps[
            (apps["term_id"] == term.term_id)
            & (apps["course_id"] == term.course_id)
            & (apps["date"] >= term.recruitment_start)
            & (apps["date"] <= effective_end)
        ]
        term_ga4 = ga4[
            (ga4["landing_page"] == term.landing_page)
            & (ga4["date"] >= term.recruitment_start)
            & (ga4["date"] <= effective_end)
        ]
        term_ads = ads_with_ch[
            (ads_with_ch["term_id"] == term.term_id)
            & (ads_with_ch["course_id"] == term.course_id)
            & (ads_with_ch["date"] >= term.recruitment_start)
            & (ads_with_ch["date"] <= effective_end)
        ]

        active_dates = set(term_apps["date"]).union(set(term_ga4["date"]))
        if not active_dates:
            continue

        # 広告出稿がある募集回、または GA4 に有料チャネル流入があるのに広告データが未登録の日を検知
        if term_ads.empty:
            paid_ga4_dates = sorted(
                set(
                    term_ga4.loc[
                        term_ga4["channel_group"].isin(PAID_CHANNELS)
                        & (term_ga4["sessions"] > 0),
                        "date",
                    ]
                )
            )
            if paid_ga4_dates:
                for d in paid_ga4_dates:
                    report.missing_ad_days.append(
                        MissingAdDay(
                            term_id=term.term_id,
                            course_name=term.course_name,
                            date=d,
                            scope="全広告媒体（未登録）",
                        )
                    )
                report.warnings.append(
                    f"広告実績データが未登録の募集回を検知 ({term.term_id}): "
                    f"GA4 に有料流入がある {len(paid_ga4_dates)} 日分の広告実績がありません（0 補完せず欠損扱い）。"
                )
        else:
            ad_dates = set(term_ads["date"])
            missing_full_dates = sorted(active_dates - ad_dates)
            for d in missing_full_dates:
                report.missing_ad_days.append(
                    MissingAdDay(
                        term_id=term.term_id,
                        course_name=term.course_name,
                        date=d,
                        scope="全広告媒体",
                    )
                )

            # 媒体単位の中抜け欠損（最初〜最後の出稿日の間で途中の日だけ欠落）を検知
            # ※末尾での停止（意図的な配信停止）を誤検知しないための設計
            for plat, p_grp in term_ads.groupby("platform"):
                p_dates = sorted(set(p_grp["date"]))
                if len(p_dates) < 2:
                    continue
                first_d, last_d = p_dates[0], p_dates[-1]
                p_date_set = set(p_dates)
                inner_missing = sorted(
                    d
                    for d in (ad_dates & active_dates)
                    if first_d < d < last_d and d not in p_date_set
                )
                for d in inner_missing:
                    report.missing_ad_days.append(
                        MissingAdDay(
                            term_id=term.term_id,
                            course_name=term.course_name,
                            date=d,
                            scope=f"{plat}（中抜け）",
                        )
                    )

        # 申込実績の欠損日検知（GA4 フォーム遷移や広告があるのに applications が 0 件の日）
        if term_apps.empty:
            ga4_active_form = set(term_ga4.loc[term_ga4["form_start"] > 0, "date"])
            expected_app_dates = ga4_active_form.union(set(term_ads["date"]))
            if expected_app_dates:
                report.warnings.append(
                    f"申込実績データが未登録の募集回を検知 ({term.term_id}): "
                    f"GA4 フォーム遷移または広告実績がある {len(expected_app_dates)} 日分の申込実績がありません。"
                )
        else:
            ga4_active_form = set(term_ga4.loc[term_ga4["form_start"] > 0, "date"])
            expected_app_dates = ga4_active_form.union(set(term_ads["date"]))
            missing_app_dates = sorted(expected_app_dates - set(term_apps["date"]))
            if missing_app_dates:
                report.warnings.append(
                    f"申込実績データ欠損日を検知 ({term.term_id}): {missing_app_dates[:5]}"
                    f"（計 {len(missing_app_dates)} 日）"
                )

    if report.missing_ad_days:
        by_date: dict[str, list[str]] = {}
        for item in report.missing_ad_days:
            if item.scope == "全広告媒体（未登録）":
                # 募集回全体未登録は上で集約警告済みのため日次連打を避ける
                continue
            by_date.setdefault(item.date, []).append(f"{item.term_id}({item.scope})")
        for d, targets in sorted(by_date.items()):
            report.warnings.append(
                f"広告実績データの欠損日を検知: {d}（対象: {', '.join(targets)}）。"
                "0 補完は行わず、日次は欠損（—）・期間 CPA は両側除外で集計します。"
            )

    # 5. GA4 募集期間外データの件数を情報通知（エラーではない）
    if not ga4.empty:
        in_period_mask = pd.Series(False, index=ga4.index)
        for term in master.itertuples(index=False):
            m = (
                (ga4["landing_page"] == term.landing_page)
                & (ga4["date"] >= term.recruitment_start)
                & (ga4["date"] <= term.recruitment_end)
            )
            in_period_mask |= m
        out_of_period_ga4 = int((~in_period_mask).sum())
        if out_of_period_ga4 > 0:
            report.notices.append(
                f"GA4 の募集期間外トラフィックが {out_of_period_ga4:,} 行格納されています"
                "（募集回ダッシュボードではデフォルトで募集期間内のみを集計します）。"
            )

    return report


def ingest_single_csv(
    source: Path | str | bytes | BinaryIO,
    file_name: str = "",
    dataset_type: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> FileImportResult:
    """単一 CSV を検証し、問題なければ DB へ冪等 UPSERT してログ記録する。"""
    init_db(db_path)
    resolved_name = file_name or (Path(source).name if isinstance(source, (Path, str)) else "uploaded.csv")
    val: ValidationResult = validate_csv(source, file_name=resolved_name, dataset_type=dataset_type)

    if not val.is_valid or val.normalized_df is None or val.dataset_type is None:
        log_import(
            dataset_type=val.dataset_type or "unknown",
            file_name=resolved_name,
            rows_processed=0,
            status="error",
            warnings=val.errors + val.warnings,
            db_path=db_path,
        )
        return FileImportResult(
            file_name=resolved_name,
            dataset_type=val.dataset_type,
            success=False,
            errors=val.errors,
            warnings=val.warnings,
            notices=val.notices,
        )

    # マスタ再取込時、すでに申込・広告実績が存在する term_id の course_id 変更を禁止して実績の孤立を防ぐ
    if val.dataset_type == DATASET_COURSE_MASTER:
        existing_apps = load_applications_daily(db_path)
        existing_ads = load_ads_daily(db_path)
        actual_term_courses: dict[str, set[str]] = {}
        for df_act in (existing_apps, existing_ads):
            if not df_act.empty:
                for tid, cid in (
                    df_act[["term_id", "course_id"]].drop_duplicates().itertuples(index=False, name=None)
                ):
                    actual_term_courses.setdefault(str(tid), set()).add(str(cid))
        if actual_term_courses:
            protected_conflicts: list[str] = []
            for idx, r in enumerate(val.normalized_df.itertuples(index=False), start=2):
                tid = str(r.term_id)
                cid = str(r.course_id)
                if tid in actual_term_courses and actual_term_courses[tid] != {cid}:
                    expected_cids = ", ".join(sorted(actual_term_courses[tid]))
                    protected_conflicts.append(
                        f"行{idx}({tid}: CSV={cid} ≠ 既存実績={expected_cids})"
                    )
            if protected_conflicts:
                err_msg = (
                    f"実績データ（申込・広告）が存在する募集回の course_id を変更しようとした行が "
                    f"{len(protected_conflicts)} 件あるため取り込みを中止しました"
                    f"（例: {', '.join(protected_conflicts[:5])}）。"
                )
                log_import(
                    dataset_type=val.dataset_type,
                    file_name=resolved_name,
                    rows_processed=0,
                    status="error",
                    warnings=[err_msg] + val.warnings,
                    db_path=db_path,
                )
                return FileImportResult(
                    file_name=resolved_name,
                    dataset_type=val.dataset_type,
                    success=False,
                    errors=[err_msg],
                    warnings=val.warnings,
                    notices=val.notices,
                )

    # マスタ登録済みの場合、既存 term_id に対する course_id 不一致行は取り込み時に拒否して二重計上を防ぐ
    if val.dataset_type in (DATASET_ADS_DAILY, DATASET_APPLICATIONS_DAILY):
        master_df = load_course_master(db_path)
        if not master_df.empty:
            term_to_course = {
                str(r.term_id): str(r.course_id) for r in master_df.itertuples(index=False)
            }
            mismatched_rows: list[str] = []
            for idx, r in enumerate(val.normalized_df.itertuples(index=False), start=2):
                tid = str(r.term_id)
                cid = str(r.course_id)
                if tid in term_to_course and cid != term_to_course[tid]:
                    mismatched_rows.append(
                        f"行{idx}({tid}: {cid} ≠ マスタ {term_to_course[tid]})"
                    )
            if mismatched_rows:
                err_msg = (
                    f"マスタの (course_id, term_id) と一致しない行が {len(mismatched_rows)} 件あるため"
                    f"取り込みを中止しました（例: {', '.join(mismatched_rows[:5])}）。"
                )
                log_import(
                    dataset_type=val.dataset_type,
                    file_name=resolved_name,
                    rows_processed=0,
                    status="error",
                    warnings=[err_msg] + val.warnings,
                    db_path=db_path,
                )
                return FileImportResult(
                    file_name=resolved_name,
                    dataset_type=val.dataset_type,
                    success=False,
                    errors=[err_msg],
                    warnings=val.warnings,
                    notices=val.notices,
                )

    upsert_fn = UPSERT_DISPATCH[val.dataset_type]
    stats = upsert_fn(val.normalized_df, db_path=db_path)
    status = "warning" if val.warnings else "success"
    log_import(
        dataset_type=val.dataset_type,
        file_name=resolved_name,
        rows_processed=stats.total_rows,
        status=status,
        warnings=val.warnings,
        db_path=db_path,
    )
    return FileImportResult(
        file_name=resolved_name,
        dataset_type=val.dataset_type,
        success=True,
        stats=stats,
        warnings=val.warnings,
        notices=val.notices,
    )


def _priority_for_file(file_name: str, source: Path | str | bytes | BinaryIO) -> tuple[int, str]:
    """同時アップロード時に course_master を必ず先頭で処理するための優先順位キー。"""
    try:
        raw_df = read_raw_csv(source)
        detected = detect_dataset_type(list(raw_df.columns), file_name)
    except Exception:
        detected = detect_dataset_type([], file_name)

    if detected in INGESTION_ORDER:
        return (INGESTION_ORDER.index(detected), file_name)
    return (len(INGESTION_ORDER), file_name)


def ingest_files(
    files: Sequence[tuple[str, Path | str | bytes | BinaryIO]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> BatchImportReport:
    """複数 CSV を優先順位（course_master 先行）で取り込み、終了後に横断検証を実行する。"""
    init_db(db_path)
    ordered_files = sorted(files, key=lambda item: _priority_for_file(item[0], item[1]))

    results: list[FileImportResult] = []
    for file_name, source in ordered_files:
        results.append(ingest_single_csv(source, file_name=file_name, db_path=db_path))

    cross_checks = run_post_import_checks(db_path=db_path)
    if cross_checks.warnings:
        log_import(
            dataset_type=DATASET_CROSS_CHECK,
            file_name="テーブル横断検証",
            rows_processed=0,
            status="warning",
            warnings=cross_checks.warnings,
            db_path=db_path,
        )
    return BatchImportReport(file_results=results, cross_checks=cross_checks)
