# jp-market-dashboard

日本株（東証内国株）の自分用ダッシュボード。売買の推奨ではありません。

- 計算はすべてローカルで実行し、成果物（`index.html` と `data.json`）だけをコミットします。GitHub Actions は使いません。
- データ：JPX上場銘柄一覧＋日足（引け後に更新）。
- `tools/fetch.py`：銘柄一覧と日足の取得（ローカル実行）
- `tools/build.py`：地合い・広がり・33業種・トレンドテンプレート・RS・スイング候補の計算 → `data.json`
- `tools/narrative.py`：物語タブ（固定の物語台帳・値動きだけのステージ・6つの時間軸・TOPIX-17業種・ステージ変化の記録）。build.py から呼ばれ `data.json` の `narrative` に書く。ルールは market-dashboard の `scripts/narrative_stage.py` と共通（コピー）

米国版のルールを移植した初版で、日本株での検証はまだです。
- `tools/market_ext.py`：市場内部スコア・資金の地図・温度マップ・期間別RS・金利・日足（表示用）
- `tools/trend_stage.py`：青の地図（Trend Color v3 と同じ式）とステージ分析
- `tools/margin.py`：信用残の分析（期日の重さは残高からの推定）。元データは `tools/fetch_extra.py` でキャッシュに取得し、コミットしない
