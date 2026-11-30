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

## 次のステップ（未着手）

- [ ] 外部資料・最新情報の確認（質問回答一覧、発注書改訂有無、第 7 回講義 AWS 環境案内、最終課題の評価基準）
- [ ] `docs/open_questions.md` の判断事項の確定（実装スコープ、重点課題、指標定義 5 論点、欠損・異常データ方針、ダミーデータ同梱方針）
- [ ] 技術スタックの選定・合意および設計判断記録の作成（`docs/`）
- [ ] システム設計・データモデル・指標仕様書・性能品質目標の作成（`docs/`）
- [ ] 作業ブランチでのアプリケーション実装および自動テスト整備
- [ ] 効果検証（M-5）・別手段での数値照合・説明資料（PDF）および `README.md`（M-7）整備
