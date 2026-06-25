# API Reference

All endpoints are under `/api`. Forecast-like outputs are historical retrieval statistics, not deterministic predictions.

## `POST /api/download`

Downloads Binance USD-M Futures klines.

Request:

```json
{"symbol":"BTCUSDT","timeframe":"1h","start":"2024-01-01T00:00:00Z","end":null,"incremental":false}
```

Response:

```json
{"symbol":"BTCUSDT","timeframe":"1h","candles":1500,"gaps":[]}
```

## `POST /api/history`

Generates rolling windows and future outcomes from stored candles.

```json
{"symbol":"BTCUSDT","timeframe":"1h","window_size":64,"future_horizon":20}
```

## `POST /api/embed`

Encodes unembedded windows and upserts vectors to Qdrant.

```json
{"symbol":"BTCUSDT","timeframe":"1h","model":"temporal_cnn","metric":"cosine","batch_size":256}
```

## `POST /api/search`

Retrieves nearest historical windows for the latest generated query window.

```json
{
  "symbol":"BTCUSDT",
  "timeframe":"1h",
  "window_size":64,
  "future_horizon":20,
  "embedding_model":"temporal_cnn",
  "distance_metric":"cosine",
  "top_k":25,
  "min_similarity":null,
  "regime_filter":{"trend":"bull","volatility":"low_volatility"}
}
```

## `POST /api/analyze`

Computes probability and return-distribution statistics from retrieved outcomes.

```json
{"matches":[{"payload":{"future_return":0.01,"maximum_drawdown":-0.02,"maximum_rally":0.04}}],"monte_carlo":true}
```

## `POST /api/export`

Exports the five requested PNG images for a query and historical occurrence.

```json
{
  "symbol":"BTCUSDT",
  "timeframe":"1h",
  "current_window_id":101,
  "historical_window_id":42,
  "pattern_number":1,
  "similarity_score":0.91,
  "future_return":0.018
}
```

## Metadata Endpoints

- `GET /api/models`
- `GET /api/timeframes`
- `GET /api/symbols`
- `GET /api/settings`
- `GET /api/statistics`
- `GET /api/gallery`
- `GET /api/history?symbol=BTCUSDT&timeframe=1h&limit=500`

