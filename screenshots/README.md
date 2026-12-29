# Screenshots Directory

## `ui-streamlit-showcase.png`

Authentic full-height capture of the live `zkml-emotion` Streamlit capability showcase (`deploy/streamlit/app.py`, `http://127.0.0.1:<port>/`, `ZKML_STREAMLIT_ENABLE_FHE=false`, `ZKML_STREAMLIT_ENABLE_ZKP=false`) after completing a fresh `"Analyse text"` execution.

- **Input & Processing Mode**: Visitor-entered text (`"We finally verified the privacy-preserving emotion classifier end-to-end and the predictions are remarkably accurate!"`) evaluated live via `AnalysisService.analyze_texts` in `Plaintext Baseline (unverified)` mode, showing `Data Source: User-entered text`, `Actual Processing Mode: Plaintext Baseline (unverified)`, all 7 Ekman emotion scores (`Anger`, `Disgust`, `Fear`, `Joy`, `Neutral`, `Sadness`, `Surprise`), Altair horizontal bar chart, native score table, per-item breakdown, and request telemetry (`125.75 ms`, `246.3 MiB` peak RSS).
- **Viewport & Dimensions**: Desktop capture at `1440 x 1981` (`PNG`, 8-bit RGBA), showing the processing mode selector, capability boundary notice, `Analyse text` / `Search Bluesky` tabs, and rendered results.
- **Sanitization & Privacy**: No credentials, tokens, app passwords, or secret keys were entered or displayed; optional capability details remained collapsed throughout capture.

## `ui-live-analysis.png`

Authentic full-page capture of the live `zkml-emotion` Flask + Gunicorn web UI (`http://127.0.0.1:5000/`, `ZKML_ENV=development`) after completing a real Bluesky emotion-analysis job.

- **Query & Privacy Mode**: Public Bluesky query `"Ethereum zero knowledge"` (`limit: 15`, `27` fetched -> `15` reranked & analyzed) executed with `fhe` (`TenSEAL CKKS FHE (Encrypted Head)`), displaying `FHE VERIFIED` (`Verified: true`, `Mock: false`, `single_node_verifiable_fhe`) and `potion_8m (poly_mlp_2layer)`.
- **Viewport & Dimensions**: Desktop full-page capture at `1440 x 2250` (`PNG`, 8-bit RGB), showing the `#sentimentForm` controls, `#privacyBadge`, `#modelProfileBadge`, summary & privacy metrics, Chart.js visualizations (`#emotionChart` doughnut, `#emotionRadarChart` radar, `#emotionBreakdownChart` per-post breakdown), and reranked `#sample-posts`.
- **Sanitization & Privacy**: The optional Bluesky credentials `<details>` section remained collapsed throughout capture; zero credentials, tokens, app passwords, or secret keys appear in the image or metadata.
