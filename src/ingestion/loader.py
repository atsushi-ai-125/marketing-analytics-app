"""4 種 CSV の一括・個別取り込み、原子的 UPSERT＋履歴記録、およびテーブル横断の欠損・整合性検証。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import BinaryIO, Sequence

from src.analytics.constants import (
    DATASET_ADS_DAILY,
    DATASET_APPLICATIONS_DAILY,
    DATASET_COURSE_MASTER,
    DATASET_CROSS_CHECK,
    DATASET_GA4_DAILY,
    INGESTION_ORDER,
)
from src.db.repository import (
    UpsertStats,
    get_reference_date_in_conn,
    get_term_actual_data_summary_in_conn,
    insert_import_log_in_conn,
    load_course_master_in_conn,
    load_cross_check_sql_snapshot,
    log_import,
    upsert_ads_daily_in_conn,
    upsert_applications_daily_in_conn,
    upsert_course_master_in_conn,
    upsert_ga4_daily_in_conn,
)
from src.db.schema import DEFAULT_DB_PATH, get_write_transaction, init_db
from src.ingestion.master_service import build_master_overview
from src.ingestion.validators import ValidationResult, detect_dataset_type, read_raw_csv, validate_csv

UPSERT_IN_CONN_DISPATCH = {
    DATASET_COURSE_MASTER: upsert_course_master_in_conn,
    DATASET_GA4_DAILY: upsert_ga4_daily_in_conn,
    DATASET_ADS_DAILY: upsert_ads_daily_in_conn,
    DATASET_APPLICATIONS_DAILY: upsert_applications_daily_in_conn,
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
    scope: str  # "全広告媒体" または "全広告媒体（未登録）" または "<媒体名>（中抜け）"


@dataclass
class CrossTableCheckReport:
    """テーブル横断の整合性・欠損日検証レポート。"""

    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    missing_ad_days: list[MissingAdDay] = field(default_factory=list)
    full_missing_days: list[tuple[str, str]] = field(default_factory=list)  # (term_id, date)


@dataclass
class BatchImportReport:
    """複数ファイル取り込み＋横断検証の総合レポート。"""

    file_results: list[FileImportResult] = field(default_factory=list)
    cross_checks: CrossTableCheckReport = field(default_factory=CrossTableCheckReport)

    @property
    def all_succeeded(self) -> bool:
        return bool(self.file_results) and all(r.success for r in self.file_results)


def _iter_calendar_dates(start_str: str, end_str: str) -> list[str]:
    """[start_str, end_str] の連続暦日リスト（YYYY-MM-DD）を返す。"""
    s_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
    e_dt = datetime.strptime(end_str, "%Y-%m-%d").date()
    if e_dt < s_dt:
        return []
    days = (e_dt - s_dt).days + 1
    return [(s_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]


def run_post_import_checks(db_path: Path | str = DEFAULT_DB_PATH) -> CrossTableCheckReport:
    """DB 内の 4 テーブルを SQL インデックス集約＋1 パス辞書処理で横断検証する（自動補完はしない）。"""
    report = CrossTableCheckReport()
    snap = load_cross_check_sql_snapshot(db_path)
    master = snap["master_df"]
    has_ga4 = bool(snap["has_ga4"])
    has_ads = bool(snap["has_ads"])
    has_apps = bool(snap["has_apps"])

    if master.empty:
        if has_ga4 or has_ads or has_apps:
            report.warnings.append(
                "講座目標マスタ (course_master) が未登録のため、募集回ごとの参照・欠損検証ができません。"
            )
        return report

    # 1. 参照整合性チェック（(course_id, term_id) および landingPage）
    unknown_ads_terms: list[str] = snap["unknown_ads_terms"]  # type: ignore[assignment]
    if unknown_ads_terms:
        report.warnings.append(
            f"ads_daily にマスタ未登録の term_id があります: {unknown_ads_terms}"
        )
    mismatched_ads: list[tuple[str, str, str]] = snap["mismatched_ads"]  # type: ignore[assignment]
    if mismatched_ads:
        samples = [f"{tid}(実績:{cid} ≠ マスタ:{exp})" for cid, tid, exp in mismatched_ads[:5]]
        report.warnings.append(
            f"ads_daily にマスタの course_id と一致しない行があります（集計対象外）: {', '.join(samples)}"
        )

    unknown_app_terms: list[str] = snap["unknown_app_terms"]  # type: ignore[assignment]
    if unknown_app_terms:
        report.warnings.append(
            f"applications_daily にマスタ未登録の term_id があります: {unknown_app_terms}"
        )
    mismatched_apps: list[tuple[str, str, str]] = snap["mismatched_apps"]  # type: ignore[assignment]
    if mismatched_apps:
        samples = [f"{tid}(実績:{cid} ≠ マスタ:{exp})" for cid, tid, exp in mismatched_apps[:5]]
        report.warnings.append(
            f"applications_daily にマスタの course_id と一致しない行があります（集計対象外）: {', '.join(samples)}"
        )

    unknown_lps: list[str] = snap["unknown_lps"]  # type: ignore[assignment]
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
    out_ads = int(snap["out_ads_count"])
    if out_ads > 0:
        report.warnings.append(
            f"ads_daily に募集期間外の日付レコードが {out_ads} 件あります。"
        )
    out_apps = int(snap["out_apps_count"])
    if out_apps > 0:
        report.warnings.append(
            f"applications_daily に募集期間外の日付レコードが {out_apps} 件あります。"
        )

    # 4. 募集期間内の欠損日検知（1 パス辞書構築 → 募集回ごと O(期間日数) 判定）
    ref_date: str | None = snap["reference_date"]  # type: ignore[assignment]
    if ref_date is not None:
        apps_by_term: dict[str, set[str]] = {}
        for tid, d_str in snap["apps_dates_rows"]:  # type: ignore[attr-defined]
            apps_by_term.setdefault(tid, set()).add(d_str)

        ads_plat_by_term: dict[str, dict[str, set[str]]] = {}
        for tid, plat, d_str in snap["ads_plat_dates_rows"]:  # type: ignore[attr-defined]
            ads_plat_by_term.setdefault(tid, {}).setdefault(plat, set()).add(d_str)

        ga4_by_lp: dict[str, list[tuple[str, bool, bool]]] = {}
        for lp_str, d_str, has_form, has_paid in snap["ga4_presence_rows"]:  # type: ignore[attr-defined]
            ga4_by_lp.setdefault(lp_str, []).append((d_str, has_form, has_paid))

        lp_term_ranges: dict[str, list[tuple[str, str, str]]] = {}
        for term in master.itertuples(index=False):
            lp_term_ranges.setdefault(str(term.landing_page), []).append(
                (str(term.term_id), str(term.recruitment_start), str(term.recruitment_end))
            )

        for term in master.itertuples(index=False):
            tid = str(term.term_id)
            lp_str = str(term.landing_page)
            rec_start = str(term.recruitment_start)
            rec_end = str(term.recruitment_end)
            effective_end = min(rec_end, ref_date)
            if effective_end < rec_start:
                continue

            other_lp_ranges = [
                (o_start, o_end)
                for o_tid, o_start, o_end in lp_term_ranges.get(lp_str, ())
                if o_tid != tid
            ]

            term_app_dates = {
                d for d in apps_by_term.get(tid, ()) if rec_start <= d <= effective_end
            }
            # GA4 の到着日（重複除外前）と、当該募集回へ帰属可能な日（同一 LP 他募集回との重複日を除外）を区別する
            raw_ga4_recs = [
                (d, hf, hp)
                for d, hf, hp in ga4_by_lp.get(lp_str, ())
                if rec_start <= d <= effective_end
            ]
            term_raw_ga4_dates = {d for d, _, _ in raw_ga4_recs}
            term_ga4_recs = [
                (d, hf, hp)
                for d, hf, hp in raw_ga4_recs
                if not any(o_start <= d <= o_end for o_start, o_end in other_lp_ranges)
            ]
            term_ga4_dates = {d for d, _, _ in term_ga4_recs}
            term_ga4_form_dates = {d for d, hf, _ in term_ga4_recs if hf}
            term_ga4_paid_dates = {d for d, _, hp in term_ga4_recs if hp}

            term_plat_map: dict[str, set[str]] = {}
            term_ad_dates: set[str] = set()
            for plat, p_set in ads_plat_by_term.get(tid, {}).items():
                in_win = {d for d in p_set if rec_start <= d <= effective_end}
                if in_win:
                    term_plat_map[plat] = in_win
                    term_ad_dates.update(in_win)

            # 全データ未着（欠落）の判定には重複除外前の GA4 到着日を含め、LP 重複による除外を未着と誤認しない
            arrived_any_source_dates = term_app_dates | term_raw_ga4_dates | term_ad_dates
            if not arrived_any_source_dates:
                continue

            # 4a. 3 種実績（申込・GA4・広告）がすべて未着の「全ソース欠落日」を連続暦日ベースで検知
            expected_calendar = _iter_calendar_dates(rec_start, effective_end)
            full_gap_dates = [d for d in expected_calendar if d not in arrived_any_source_dates]
            if full_gap_dates:
                for d in full_gap_dates:
                    report.full_missing_days.append((tid, d))
                report.warnings.append(
                    f"全データ（申込・GA4・広告）が欠落している日を検知 ({tid}): "
                    f"{full_gap_dates[:5]}（計 {len(full_gap_dates)} 日）。"
                    "0 補完は行わず、グラフ上は欠損・空白として表示します。"
                )

            active_dates = term_app_dates | term_ga4_dates

            # 4b. 広告欠損日（未登録・全欠損・媒体中抜け）
            if not term_ad_dates:
                if term_ga4_paid_dates:
                    sorted_paid = sorted(term_ga4_paid_dates)
                    for d in sorted_paid:
                        report.missing_ad_days.append(
                            MissingAdDay(
                                term_id=tid,
                                course_name=str(term.course_name),
                                date=d,
                                scope="全広告媒体（未登録）",
                            )
                        )
                    report.warnings.append(
                        f"広告実績データが未登録の募集回を検知 ({tid}): "
                        f"GA4 に有料流入がある {len(sorted_paid)} 日分の広告実績がありません（0 補完せず欠損扱い）。"
                    )
            else:
                missing_full_dates = sorted(active_dates - term_ad_dates)
                for d in missing_full_dates:
                    report.missing_ad_days.append(
                        MissingAdDay(
                            term_id=tid,
                            course_name=str(term.course_name),
                            date=d,
                            scope="全広告媒体",
                        )
                    )

                # 媒体単位の中抜け欠損（最初〜最後の出稿日の間で途中の日だけ欠落）を検知
                # ※末尾での停止（意図的な配信停止）を誤検知しないため first_d < d < last_d に限定
                common_ad_active = term_ad_dates & active_dates
                for plat, p_date_set in sorted(term_plat_map.items()):
                    if len(p_date_set) < 2:
                        continue
                    first_d = min(p_date_set)
                    last_d = max(p_date_set)
                    inner_missing = sorted(
                        d for d in common_ad_active if first_d < d < last_d and d not in p_date_set
                    )
                    for d in inner_missing:
                        report.missing_ad_days.append(
                            MissingAdDay(
                                term_id=tid,
                                course_name=str(term.course_name),
                                date=d,
                                scope=f"{plat}（中抜け）",
                            )
                        )

            # 4c. 申込実績の欠損日検知（GA4 フォーム遷移や広告があるのに applications が無い日）
            expected_app_dates = term_ga4_form_dates | term_ad_dates
            if not term_app_dates:
                if expected_app_dates:
                    report.warnings.append(
                        f"申込実績データが未登録の募集回を検知 ({tid}): "
                        f"GA4 フォーム遷移または広告実績がある {len(expected_app_dates)} 日分の申込実績がありません。"
                    )
            else:
                missing_app_dates = sorted(expected_app_dates - term_app_dates)
                if missing_app_dates:
                    report.warnings.append(
                        f"申込実績データ欠損日を検知 ({tid}): {missing_app_dates[:5]}"
                        f"（計 {len(missing_app_dates)} 日）"
                    )

    if report.missing_ad_days:
        by_date: dict[str, list[str]] = {}
        for item in report.missing_ad_days:
            if item.scope == "全広告媒体（未登録）":
                continue
            by_date.setdefault(item.date, []).append(f"{item.term_id}({item.scope})")
        for d, targets in sorted(by_date.items()):
            report.warnings.append(
                f"広告実績データの欠損日を検知: {d}（対象: {', '.join(targets)}）。"
                "0 補完は行わず、日次は欠損（—）・期間 CPA は両側除外で集計します。"
            )

    # 5. GA4 募集期間外データの件数を情報通知（エラーではない）
    out_of_period_ga4 = int(snap["out_of_period_ga4"])
    if out_of_period_ga4 > 0:
        report.notices.append(
            f"GA4 の募集期間外トラフィックが {out_of_period_ga4:,} 行格納されています"
            "（募集回ダッシュボードではデフォルトで募集期間内のみを集計します）。"
        )

    return report


def _check_master_csv_protection_in_conn(conn, norm_df) -> list[str]:
    """course_master CSV 再取込時の保護検証（R-2 管理画面と同一基準）。

    - 実績データ（申込・広告・期間内 GA4）が存在する、または終了済みの既存募集回について、
      course_id または landing_page を変更する行を禁止する。
    - マスタ未登録の term_id でも、applications_daily / ads_daily に直接実績行が残存している場合、
      その course_id と矛盾する登録を禁止する。
    """
    existing_master = load_course_master_in_conn(conn)
    errors: list[str] = []

    if not existing_master.empty:
        actuals = get_term_actual_data_summary_in_conn(conn)
        ref_date = get_reference_date_in_conn(conn)
        _, status_map = build_master_overview(existing_master, actuals, ref_date)
        orig_by_tid = {
            str(r.term_id): (str(r.course_id), str(r.landing_page))
            for r in existing_master.itertuples(index=False)
        }
        cid_conflicts: list[str] = []
        lp_conflicts: list[str] = []
        for idx, r in enumerate(norm_df.itertuples(index=False), start=2):
            tid = str(r.term_id)
            if tid not in orig_by_tid:
                continue
            info = status_map.get(tid)
            if info is None or not info.lock_course_and_lp:
                continue
            orig_cid, orig_lp = orig_by_tid[tid]
            if str(r.course_id) != orig_cid:
                cid_conflicts.append(f"行{idx}({tid}: CSV={r.course_id} ≠ 既存={orig_cid})")
            if str(r.landing_page) != orig_lp:
                lp_conflicts.append(f"行{idx}({tid}: CSV={r.landing_page} ≠ 既存={orig_lp})")
        if cid_conflicts:
            errors.append(
                f"実績データが存在する、または終了済みの募集回の course_id を変更しようとした行が "
                f"{len(cid_conflicts)} 件あるため取り込みを中止しました"
                f"（例: {', '.join(cid_conflicts[:5])}）。"
            )
        if lp_conflicts:
            errors.append(
                f"実績データ（申込・広告・GA4）が存在する、または終了済みの募集回の landing_page を変更しようとした行が "
                f"{len(lp_conflicts)} 件あるため取り込みを中止しました"
                f"（例: {', '.join(lp_conflicts[:5])}）。"
            )

    # マスタ未登録だが実績行だけ直接残存している term_id の course_id 矛盾も保護
    orphan_actual_courses: dict[str, set[str]] = {}
    for table in ("applications_daily", "ads_daily"):
        for r in conn.execute(f"SELECT DISTINCT term_id, course_id FROM {table}").fetchall():
            orphan_actual_courses.setdefault(str(r[0]), set()).add(str(r[1]))
    if orphan_actual_courses:
        orphan_conflicts: list[str] = []
        for idx, r in enumerate(norm_df.itertuples(index=False), start=2):
            tid = str(r.term_id)
            cid = str(r.course_id)
            if tid in orphan_actual_courses and orphan_actual_courses[tid] != {cid}:
                exp = ", ".join(sorted(orphan_actual_courses[tid]))
                orphan_conflicts.append(f"行{idx}({tid}: CSV={cid} ≠ 既存実績={exp})")
        if orphan_conflicts and not errors:
            errors.append(
                f"既存実績データ（申込・広告）の course_id と矛盾する行が "
                f"{len(orphan_conflicts)} 件あるため取り込みを中止しました"
                f"（例: {', '.join(orphan_conflicts[:5])}）。"
            )

    return errors


def ingest_single_csv(
    source: Path | str | bytes | BinaryIO,
    file_name: str = "",
    dataset_type: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> FileImportResult:
    """単一 CSV を検証し、問題なければ単一トランザクション内で冪等 UPSERT＋履歴記録する。"""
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

    with get_write_transaction(db_path) as conn:
        # 1. マスタ再取込保護（R-2 管理画面と同一基準で course_id / landing_page 紐づけ破壊を防止）
        if val.dataset_type == DATASET_COURSE_MASTER:
            prot_errors = _check_master_csv_protection_in_conn(conn, val.normalized_df)
            if prot_errors:
                insert_import_log_in_conn(
                    conn=conn,
                    dataset_type=val.dataset_type,
                    file_name=resolved_name,
                    rows_processed=0,
                    status="error",
                    warnings=prot_errors + val.warnings,
                )
                return FileImportResult(
                    file_name=resolved_name,
                    dataset_type=val.dataset_type,
                    success=False,
                    errors=prot_errors,
                    warnings=val.warnings,
                    notices=val.notices,
                )

        # 2. 申込・広告実績の参照整合性保護（マスタ登録済み時は未登録 term_id および course_id 不一致を拒否）
        if val.dataset_type in (DATASET_ADS_DAILY, DATASET_APPLICATIONS_DAILY):
            master_df = load_course_master_in_conn(conn)
            if not master_df.empty:
                term_to_course = {
                    str(r.term_id): str(r.course_id) for r in master_df.itertuples(index=False)
                }
                unknown_rows: list[str] = []
                mismatched_rows: list[str] = []
                for idx, r in enumerate(val.normalized_df.itertuples(index=False), start=2):
                    tid = str(r.term_id)
                    cid = str(r.course_id)
                    if tid not in term_to_course:
                        unknown_rows.append(f"行{idx}({tid})")
                    elif cid != term_to_course[tid]:
                        mismatched_rows.append(
                            f"行{idx}({tid}: {cid} ≠ マスタ {term_to_course[tid]})"
                        )
                ref_errors: list[str] = []
                if unknown_rows:
                    ref_errors.append(
                        f"講座目標マスタに未登録の term_id を含む行が {len(unknown_rows)} 件あるため"
                        f"取り込みを中止しました（例: {', '.join(unknown_rows[:5])}）。"
                        "先に「⚙️ 講座・目標管理」または course_master.csv で募集回を登録してください。"
                    )
                if mismatched_rows:
                    ref_errors.append(
                        f"マスタの (course_id, term_id) と一致しない行が {len(mismatched_rows)} 件あるため"
                        f"取り込みを中止しました（例: {', '.join(mismatched_rows[:5])}）。"
                    )
                if ref_errors:
                    insert_import_log_in_conn(
                        conn=conn,
                        dataset_type=val.dataset_type,
                        file_name=resolved_name,
                        rows_processed=0,
                        status="error",
                        warnings=ref_errors + val.warnings,
                    )
                    return FileImportResult(
                        file_name=resolved_name,
                        dataset_type=val.dataset_type,
                        success=False,
                        errors=ref_errors,
                        warnings=val.warnings,
                        notices=val.notices,
                    )

        # 3. UPSERT と成功履歴記録を同一トランザクション内で原子的に確定する
        upsert_fn = UPSERT_IN_CONN_DISPATCH[val.dataset_type]
        stats = upsert_fn(conn, val.normalized_df)
        status = "warning" if val.warnings else "success"
        insert_import_log_in_conn(
            conn=conn,
            dataset_type=val.dataset_type,
            file_name=resolved_name,
            rows_processed=stats.total_rows,
            status=status,
            warnings=val.warnings,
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
