"""O-3（着地予測・フォーキャスト）UI 統合テスト（Streamlit AppTest）。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.db.repository import upsert_applications_daily, upsert_course_master
from src.db.schema import init_db

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _term(
    term_id: str,
    course_id: str,
    course_name: str,
    start: str,
    end: str,
    target: int = 200,
) -> dict[str, object]:
    end_dt = date.fromisoformat(end)
    return {
        "term_id": term_id,
        "course_id": course_id,
        "course_name": course_name,
        "landing_page": f"/{course_id.lower()}/",
        "term_name": term_id,
        "recruitment_start": start,
        "recruitment_end": end,
        "course_start": (end_dt + timedelta(days=10)).isoformat(),
        "target_applications": target,
        "ad_budget_jpy": 150000,
    }


def _apps(course_id: str, term_id: str, start: str, values: list[int]) -> list[dict[str, object]]:
    st_dt = date.fromisoformat(start)
    return [
        {
            "date": (st_dt + timedelta(days=i)).isoformat(),
            "course_id": course_id,
            "term_id": term_id,
            "applications": int(v),
        }
        for i, v in enumerate(values)
    ]


@pytest.mark.ui
def test_forecast_page_empty_db_and_linear_fallback(tmp_path: Path) -> None:
    """空 DB 時の案内表示と、完了回 0 件時の線形フォールバック描画を検証する。"""
    empty_db = tmp_path / "empty_fc.db"
    init_db(empty_db)
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(empty_db)
    at.run()
    at.sidebar.radio(key="sidebar_nav_radio").set_value("🔮 着地予測").run()
    assert not at.exception
    assert any("まだデータが取り込まれていません" in m.value for m in at.info)

    # 完了回 0 件・募集中 1 件の DB
    lin_db = tmp_path / "linear_fc.db"
    init_db(lin_db)
    upsert_course_master(
        pd.DataFrame([_term("ACT-LIN", "C01", "新規講座", "2026-08-01", "2026-08-20", target=100)]),
        db_path=lin_db,
    )
    upsert_applications_daily(
        pd.DataFrame(_apps("C01", "ACT-LIN", "2026-08-01", [5] * 10)),
        db_path=lin_db,
    )
    at_lin = AppTest.from_file(APP_FILE, default_timeout=20)
    at_lin.session_state["db_path"] = str(lin_db)
    at_lin.run()
    assert not at_lin.exception
    # 目標進捗一覧の「着地見込み【推定】」列を確認
    assert len(at_lin.dataframe) >= 1
    assert "着地見込み【推定】" in at_lin.dataframe[0].value.columns

    at_lin.sidebar.radio(key="sidebar_nav_radio").set_value("🔮 着地予測").run()
    assert not at_lin.exception
    assert any("着地予測" in t.value for t in at_lin.title)
    assert any("暫定線形外挿" in m.value for m in at_lin.info)


@pytest.mark.ui
def test_forecast_page_full_render_and_backtest_button(tmp_path: Path) -> None:
    """完了 2 回＋募集中 3 回（正常＋R-A帯、欠損、蓄積中）で着地予測画面とバックテストボタンを検証する。"""
    db = tmp_path / "full_fc.db"
    init_db(db)
    master_df = pd.DataFrame(
        [
            _term("DONE-1", "C01", "基礎講座", "2026-01-01", "2026-01-20", target=200),
            _term("DONE-2", "C02", "応用講座", "2026-02-01", "2026-02-20", target=200),
            _term("ACT-OK", "C03", "実践講座", "2026-08-01", "2026-08-20", target=180),
            _term("ACT-MISS", "C04", "発展講座", "2026-08-01", "2026-08-20", target=200),
            _term("ACT-SHORT", "C05", "短期講座", "2026-08-08", "2026-08-20", target=100),
        ]
    )
    apps_df = pd.DataFrame(
        _apps("C01", "DONE-1", "2026-01-01", [15, 10, 10, 10, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 10, 10, 15, 20, 20, 30])
        + _apps("C02", "DONE-2", "2026-02-01", [10] * 20)
        + _apps("C03", "ACT-OK", "2026-08-01", [10] * 10)  # Day 10 (50%) -> 100件
        + _apps("C04", "ACT-MISS", "2026-08-01", [10] * 8)  # Day 10 のうち 8 日のみ -> 欠損2日
        + _apps("C05", "ACT-SHORT", "2026-08-08", [10] * 3)  # Day 3 -> 蓄積中
    )
    upsert_course_master(master_df, db_path=db)
    upsert_applications_daily(apps_df, db_path=db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.session_state["db_path"] = str(db)
    at.run()
    assert not at.exception
    # M-3 目標進捗一覧の「着地見込み【推定】」列が描画されている
    prog_df = at.dataframe[0].value
    assert "着地見込み【推定】" in prog_df.columns

    # 着地予測ページへ遷移
    at.sidebar.radio(key="sidebar_nav_radio").set_value("🔮 着地予測").run()
    assert not at.exception
    assert any("着地予測" in t.value for t in at.title)

    # 算出可能な ACT-OK が初期選択され、R-A シナリオ幅注記が表示される
    assert at.selectbox(key="forecast_term_select").value == "ACT-OK"
    assert len(at.dataframe) == 1
    all_captions = " ".join(c.value for c in at.caption)
    assert "過去の形状によるシナリオ幅" in all_captions
    assert "欠損日の 0 補完なし" in all_captions

    # セクション 3 明示ボタン押下でバックテスト要約表が表示される
    bt_btn = next(b for b in at.button if b.key == "forecast_run_backtest_btn")
    bt_btn.click().run()
    assert not at.exception
    assert len(at.dataframe) == 2
    bt_table = at.dataframe[1].value
    assert "評価軸" in bt_table.columns
    assert "時系列順（主）" in bt_table["評価軸"].tolist()

    # 欠損講座を選択してエラーが出ないことを確認
    at.selectbox(key="forecast_term_select").set_value("ACT-MISS").run()
    assert not at.exception
    assert any("欠損" in w.value for w in at.warning)
