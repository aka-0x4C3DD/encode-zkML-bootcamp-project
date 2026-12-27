# Screenshots Directory

## `ui-live-analysis.png`

Authentic full-page capture of the live `zkml-emotion` Flask + Gunicorn web UI (`http://127.0.0.1:5000/`, `ZKML_ENV=development`) after completing a real Bluesky emotion-analysis job.

- **Query & Privacy Mode**: Public Bluesky query `"Ethereum zero knowledge"` (`limit: 15`, `27` fetched -> `15` reranked & analyzed) executed with `fhe` (`TenSEAL CKKS FHE (Encrypted Head)`), displaying `FHE VERIFIED` (`Verified: true`, `Mock: false`, `single_node_verifiable_fhe`) and `potion_8m (poly_mlp_2layer)`.
- **Viewport & Dimensions**: Desktop full-page capture at `1440 x 2250` (`PNG`, 8-bit RGB), showing the `#sentimentForm` controls, `#privacyBadge`, `#modelProfileBadge`, summary & privacy metrics, Chart.js visualizations (`#emotionChart` doughnut, `#emotionRadarChart` radar, `#emotionBreakdownChart` per-post breakdown), and reranked `#sample-posts`.
- **Sanitization & Privacy**: The optional Bluesky credentials `<details>` section remained collapsed throughout capture; zero credentials, tokens, app passwords, or secret keys appear in the image or metadata.
