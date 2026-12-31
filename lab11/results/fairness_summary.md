| attribute   | method                                    |   accuracy |   demographic_parity_diff |   equalized_odds_diff |
|:------------|:------------------------------------------|-----------:|--------------------------:|----------------------:|
| sex         | baseline (threshold 0.5)                  |     0.8577 |                  0.1658   |               0.0681  |
| sex         | per-group thresholds, equal TPR           |     0.8548 |                  0.1351   |               0.04842 |
| sex         | per-group thresholds, equal positive rate |     0.8342 |                  0.007485 |               0.3196  |
| race        | baseline (threshold 0.5)                  |     0.8577 |                  0.1726   |               0.2649  |
| race        | per-group thresholds, equal TPR           |     0.8567 |                  0.1566   |               0.1161  |
| race        | per-group thresholds, equal positive rate |     0.847  |                  0.2068   |               0.3716  |