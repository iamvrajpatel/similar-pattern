# Pattern Find

Retrieval-augmented probabilistic pattern matching for Binance USD-M Futures.

Pattern Find downloads historical OHLCV candles, generates rolling market windows, computes technical features, embeds each window, stores vectors in Qdrant, retrieves similar historical occurrences, analyzes what happened afterward, exports PNG snapshots, and exposes a pure HTML dashboard for manual research.

This is not a supervised prediction model. It is a retrieval-based research platform. All outputs are historical probabilities and distributions, never certainty or trading advice.

## Run Locally

Local mode uses SQLite for metadata and is the fastest way to open the dashboard.

```bash
python run.py
```

Open:

```text
http://localhost:8000
```

Local mode can download candles, generate windows, and view dashboard pages without Postgres. Embedding and similarity search require Qdrant.

Start local Qdrant only:

```bash
docker compose -f docker-compose.local.yml up -d
python run.py
```

## Run With Docker Compose

Docker Compose mode runs FastAPI, PostgreSQL, and Qdrant together.

```bash
docker compose up --build
```

Open:

```text
http://localhost:8000
```

Alembic migrations are included:

```bash
docker compose run --rm api alembic upgrade head
```

## Platform Interaction Steps

Use the dashboard pages in this order for a complete research run.

1. Open `Dashboard` or `Historical Downloader`.
2. Select:
   - Symbol, for example `BTCUSDT`
   - Timeframe, for example `15m` or `1h`
   - Start and end dates for a small first test
3. Click `Download`.
   - A loader appears while Binance data is being fetched.
   - A top-right toast shows success or failure.
4. Open `Dashboard`.
5. Select the same symbol/timeframe.
6. Choose a window size, for example `64`.
7. Choose a future horizon, for example `20`.
8. Click `Generate Windows`.
9. Start Qdrant if it is not already running:
   ```bash
   docker compose -f docker-compose.local.yml up -d
   ```
10. Click `Generate Embeddings`.
11. Choose distance metric, top-k, and optional regime filters.
12. Click `Run Similarity Search`.
13. Click `Analyze Probabilities`.
14. Review the JSON output panel and charts.
15. Use `Pattern Gallery` after image exports are created.

For the first test, download a small range first, such as one day of `BTCUSDT` `15m` candles. For window generation, make sure the downloaded candle count is greater than `window_size + future_horizon`.

## Dashboard Pages

- `Dashboard`: Main end-to-end workflow controls.
- `Historical Downloader`: Binance candle download and incremental resume.
- `Embedding Generator`: Batch embedding creation and Qdrant storage.
- `Vector Database`: Metadata counts and vector workflow status.
- `Similarity Search`: Nearest-neighbor retrieval controls.
- `Probability Analysis`: Retrieved outcome statistics and histograms.
- `Pattern Gallery`: Exported PNG review grid.
- `Research Sessions`: Session-oriented research area.
- `Settings`: Current runtime configuration.

## API Workflow

1. Download candles with `POST /api/download`.
2. Generate rolling windows with `POST /api/history`.
3. Generate embeddings with `POST /api/embed`.
4. Search similar windows with `POST /api/search`.
5. Analyze retrieved outcomes with `POST /api/analyze`.
6. Export image snapshots with `POST /api/export`.
7. Review exported images with `GET /api/gallery`.

## Example Requests

Download a small candle range:

```bash
curl -X POST http://localhost:8000/api/download \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"BTCUSDT","timeframe":"15m","start":"2024-01-01T00:00:00Z","end":"2024-01-02T00:00:00Z"}'
```

Generate windows:

```bash
curl -X POST http://localhost:8000/api/history \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"BTCUSDT","timeframe":"15m","window_size":64,"future_horizon":20}'
```

Generate embeddings:

```bash
curl -X POST http://localhost:8000/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"BTCUSDT","timeframe":"15m","model":"temporal_cnn","metric":"cosine","batch_size":256}'
```

Run similarity search:

```bash
curl -X POST http://localhost:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"BTCUSDT","timeframe":"15m","window_size":64,"future_horizon":20,"top_k":25,"distance_metric":"cosine","regime_filter":{"trend":"bull"}}'
```

Analyze retrieved matches:

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"matches":[{"payload":{"future_return":0.012,"maximum_drawdown":-0.01,"maximum_rally":0.02}},{"payload":{"future_return":-0.004,"maximum_drawdown":-0.02,"maximum_rally":0.006}}]}'
```

## Validation And Feedback

The API returns structured JSON errors instead of raw tracebacks for expected failures.

Examples:

- Invalid timeframe returns `422`.
- Not enough candles to generate windows returns `422`.
- Qdrant unavailable during embedding/search returns `503`.
- Database failures return structured JSON and are logged server-side.

The dashboard shows:

- A loader overlay while actions are running.
- A success toast when an action completes.
- A failure toast with server error details when an action fails.

## Configuration

- `settings.local.yaml`: Used by `python run.py`; metadata is stored in local SQLite.
- `settings.yaml`: Used by Docker Compose; metadata is stored in PostgreSQL.
- `docker-compose.local.yml`: Starts Qdrant only for local development.
- `docker-compose.yml`: Starts the full stack.

## Architecture

- `domain`: Entities and domain exceptions.
- `application`: Feature engineering, windows, embeddings, analysis, exports, and orchestration pipelines.
- `infrastructure`: SQLAlchemy models/repositories, Binance client, Qdrant vector store, config, logging.
- `api`: FastAPI schemas, dependencies, and controllers.
- `views`: Server-rendered dashboard templates and static assets.

The default embedding engine is a deterministic Temporal CNN with optional checkpoint loading. Additional models should implement the `EmbeddingEncoder` interface and be registered in `EncoderFactory` only when functional.

## Troubleshooting

Qdrant is not reachable:

```bash
docker compose -f docker-compose.local.yml up -d
```

Port `8000` is already in use:

```bash
PATTERN_FIND_PORT=8080 python run.py
```

Not enough candles to generate windows:

Download more historical data or choose a smaller window/horizon. You need more candles than:

```text
window_size + future_horizon
```

Docker permission denied:

Make sure your user can access the Docker daemon, or run the local SQLite mode with:

```bash
python run.py
```

## Performance Notes

- Binance pagination uses the futures kline max limit of `1500`.
- Embeddings are processed in configurable batches and written to Qdrant.
- Qdrant collections are separated by model, dimension, and metric.
- Feature matrices are stored with windows for reproducible embedding and search.
- For large histories, process one symbol/timeframe at a time.

