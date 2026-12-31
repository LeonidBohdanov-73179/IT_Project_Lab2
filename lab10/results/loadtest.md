| users | requests | failures | requests/s | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5049 | 0 | 180.0 | 5 | 8 | 10 |
| 10 | 8236 | 0 | 290.9 | 28 | 43 | 61 |
| 50 | 8187 | 0 | 286.9 | 140 | 200 | 280 |
| 100 | 8065 | 0 | 283.2 | 290 | 390 | 520 |

30 s per level, 1 uvicorn worker, client and server on the same machine (Windows-10-10.0.19045-SP0).
