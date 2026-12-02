# TASKS.md

マーケ数値管理Appのタスクと進捗を管理するファイルです。

## 完了済み

- [x] Python と Git の動作確認
- [x] プロジェクト専用 Python 仮想環境（`.venv`）の確認・再利用
- [x] 初期ファイル・ディレクトリ作成（`AGENTS.md`, `README.md`, `TASKS.md`, `.gitignore`, `docs/`, `private/`）
- [x] `.gitignore` への除外設定（仮想環境、キャッシュ、認証情報、`private/` など）
- [x] `AGENTS.md` への品質・データ・設計ルール追記（実測値/推定値の区別、自動テスト、設計判断記録）
- [x] 初回コミット作成（`chore: initialize project structure`）および `origin/main` への push
- [x] 発注書（第 1.0 版）の要件分析・受入条件案の整理（`docs/requirements.md`）
- [x] 提供ダミーデータ 4 CSV および同梱 `README.md` の全件調査・整合性検証・分析課題整理（`docs/data_analysis.md`）
- [x] 未確定事項・確認課題の洗い出し（`docs/open_questions.md`）
- [x] `AGENTS.md` へのルール追記（指標定義・データ検証の厳守、意思決定・学習サポート）
- [x] Step 1 確定：フェーズ 1（必須要件 M-1〜M-7）の重点課題・指標定義（CVR / CPA / 進捗ペース）・異常データ処理ルール・性能品質 4 観点目標の合意および仕様書作成（`docs/metrics_and_policy.md`）
- [x] Step 2 作成：技術スタック選定（Streamlit / pandas / Plotly / SQLite / pytest）の合意およびシステム設計・DB 設計・画面設計書作成（`docs/architecture.md`）
- [x] Step 3 完了：実装ブランチ `feat/mvp-core` での環境整備（`.gitignore`, `AGENTS.md`, `requirements.txt`）・必須機能実装（M-1 / M-2 / M-3）および自動テスト 14 件全件パス

## 次のステップ（未着手）

- [ ] 外部資料・最新情報の確認（質問回答一覧、発注書改訂有無、第 7 回講義 AWS 環境案内、最終課題の評価基準、ダミーデータ同梱可否）
- [ ] Step 3 ブラウザ実機確認・`feat/mvp-core` のコミット・push・PR マージ
- [ ] Step 4：効果検証（M-5：4 観点実測）・別手段での数値照合
- [ ] Step 4：効果検証（M-5：4 観点実測）・別手段での数値照合
- [ ] Step 5：運用手順書および `README.md`（M-4, M-7）・機密情報確認（M-6）・説明資料（PDF）整備
- [ ] （フェーズ 2・将来拡張）推奨要件（R-1〜R-3）・任意要件（O-1〜）の追加検討・実装
