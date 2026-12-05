# マーケ数値管理App (`marketing-analytics-app`)

講座 LP のマーケティング数値（GA4・広告実績・申込実績・講座目標マスタ）を一元管理・可視化するためのアプリケーション用リポジトリです。  
現在、**フェーズ 1（必須要件 M-1〜M-3）の実装および検証**を進めており、要件定義・指標定義・システム設計・技術スタックは確定済みです。

## 要件定義の概要

- **対象スコープ（フェーズ 1）**: 必須要件（M-1〜M-7）の充足を最優先とし、将来的な推奨要件（R-1〜R-3）および任意要件（O-1〜）へ拡張しやすい 3 層構造で設計しています。
- **重点を置く課題**: 課題③「目標進捗と異常（キーイベント動向）の早期把握」を主軸に据え、課題①「数値の集約・一元可視化」および課題②「運用負荷・属人化の削減」を支える土台として一体で解決します。
- **主な機能要件（実装対象）**:
  - **M-1（データ取り込み・検証）**: 4 種 CSV（GA4 / 広告 / 申込 / 講座目標マスタ）の一括・個別取り込み、日付書式（`YYYYMMDD` → `YYYY-MM-DD`）正規化、冪等 UPSERT、広告欠損日・不整合の検知と警告（自動補完禁止）。
  - **M-2（流入チャネル別時系列ダッシュボード）**: 講座・チャネル・期間での絞り込み、全体実申込 CVR とチャネル別 3 段階 CVR（GA4 基準）の分離表示、主指標 CPA（GA4 本申込基準）と補助指標 CPA（媒体申告 CV 基準）の併記。
  - **M-3（目標進捗・ギャップの可視化）**: 完了済み募集回の過去実績 U 字カーブ基準（中央値）を用いた進捗ペース判定、遅れ講座の強調表示、残日数・必要日次ペース・直近 7 日平均・予算消化率の併記。

詳細な要件・指標定義・設計判断は以下のドキュメントに整理しています。

- [docs/requirements.md](docs/requirements.md) — 要件分析書（必須 M / 推奨 R / 任意 O）
- [docs/metrics_and_policy.md](docs/metrics_and_policy.md) — 指標定義（CVR / CPA / 進捗判定）・異常データ処理ルール・品質目標
- [docs/architecture.md](docs/architecture.md) — 技術スタック選定・システム構成・DB 設計・画面設計
- [docs/data_analysis.md](docs/data_analysis.md) — 提供ダミーデータの調査・分析課題整理
- [docs/discussion_notes.md](docs/discussion_notes.md) — 壁打ち検討メモ・今後の課題ノート

## 技術スタック

| レイヤー | 採用技術 | 用途 | ライセンス |
|---|---|---|---|
| 実行言語 | Python 3.12（`.venv/`） | アプリ本体・データ処理・テスト全般 | PSF License |
| Web UI | Streamlit (`>=1.50,<2.0`) | 3 画面構成のダッシュボード・CSV アップロード | Apache-2.0 |
| データ処理 | pandas (`>=2.2,<3.0`) | CSV 読込・日付正規化・各種集計 | BSD-3-Clause |
| 可視化 | Plotly (`>=6.0,<7.0`) | 時系列グラフ・ホバー表示 | MIT |
| データ保存 | SQLite（標準 `sqlite3`） | ローカル DB 永続化・UPSERT・取込ログ | Public Domain |
| 自動テスト | pytest (`>=8.3,<10.0`) | 取込検証・集計ロジック・境界値テスト | MIT |

## ディレクトリ構成

```text
marketing-analytics-app/
├── .venv/                  # プロジェクト専用の Python 仮想環境（Git 管理外）
├── .streamlit/             # Streamlit テーマ・UI 設定
├── app.py                  # Streamlit エントリーポイント
├── requirements.txt        # 最小依存ライブラリ定義
├── AGENTS.md               # AI エージェントおよび開発者向けの運用ルール・制約
├── README.md               # プロジェクト概要・要件・技術スタック・起動手順（本ファイル）
├── TASKS.md                # タスク一覧・進捗管理
├── src/
│   ├── db/                 # SQLite スキーマ定義・リポジトリ（UPSERT・取得）
│   ├── ingestion/          # CSV バリデータ・ローダー・欠損日検知
│   ├── analytics/          # 進捗判定・CVR/CPA 集計ロジック・共通定数
│   └── ui/                 # 画面（進捗一覧 / チャネル分析 / データ取込）と共通部品
├── tests/                  # pytest 自動テスト群
├── data/                   # ローカル SQLite DB 保存先（Git 管理外）
├── docs/                   # 要件定義・設計・分析ドキュメント
└── private/                # 機密データ・配布原本・ローカル作業ファイル（Git 管理外）
```

## 開発環境・起動手順

### 1. 仮想環境の有効化（Windows PowerShell）

```powershell
.\.venv\Scripts\Activate.ps1
```

無効化する場合:

```powershell
deactivate
```

### 2. 依存ライブラリのインストール（初回・更新時）

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 3. アプリの起動

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. 自動テストの実行

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 運用上の注意

- 合意済み技術スタック以外のライブラリ追加が必要な場合は、事前に用途と理由を確認・合意のうえで行います。
- 認証情報（`.env` 等）、マーケティング実データ、取り込み済み SQLite DB（`data/*.db`）、配布原本（`private/`）は Git 管理外に置き、コミットしないでください。
- 配布 CSV は **UTF-8（BOM なし）** のため、Windows 版 Excel でそのまま開いて上書き保存すると文字化け・破損の原因になります。中身を確認する場合はテキストエディタや Excel の「データ → テキストまたは CSV から（UTF-8 指定）」を利用してください。
- GitHub への `push` は事前確認・承認のうえで行います。
