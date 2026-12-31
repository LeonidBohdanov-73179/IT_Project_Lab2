| attribute   | method                                    | group              |     n |   n_positive |   accuracy |   positive_rate |    TPR |     FPR |
|:------------|:------------------------------------------|:-------------------|------:|-------------:|-----------:|----------------:|-------:|--------:|
| sex         | baseline (threshold 0.5)                  | Female             |  4857 |          553 |     0.931  |         0.07906 | 0.5443 | 0.01928 |
| sex         | baseline (threshold 0.5)                  | Male               |  9796 |         2953 |     0.8214 |         0.2449  | 0.6099 | 0.08739 |
| sex         | per-group thresholds, equal TPR           | Female             |  4857 |          553 |     0.9263 |         0.1027  | 0.6275 | 0.03532 |
| sex         | per-group thresholds, equal TPR           | Male               |  9796 |         2953 |     0.8194 |         0.2379  | 0.595  | 0.08374 |
| sex         | per-group thresholds, equal positive rate | Female             |  4857 |          553 |     0.8756 |         0.1991  | 0.8282 | 0.1183  |
| sex         | per-group thresholds, equal positive rate | Male               |  9796 |         2953 |     0.8136 |         0.1916  | 0.5086 | 0.0548  |
| race        | baseline (threshold 0.5)                  | Amer-Indian-Eskimo |   138 |           21 |     0.8913 |         0.1014  | 0.4762 | 0.03419 |
| race        | baseline (threshold 0.5)                  | Asian-Pac-Islander |   461 |          127 |     0.8243 |         0.243   | 0.622  | 0.0988  |
| race        | baseline (threshold 0.5)                  | Black              |  1471 |          188 |     0.9137 |         0.09585 | 0.5372 | 0.03118 |
| race        | baseline (threshold 0.5)                  | Other              |   128 |           14 |     0.8984 |         0.07031 | 0.3571 | 0.03509 |
| race        | baseline (threshold 0.5)                  | White              | 12455 |         3156 |     0.8515 |         0.2013  | 0.6042 | 0.06452 |
| race        | per-group thresholds, equal TPR           | Amer-Indian-Eskimo |   138 |           21 |     0.8913 |         0.1449  | 0.619  | 0.05983 |
| race        | per-group thresholds, equal TPR           | Asian-Pac-Islander |   461 |          127 |     0.8308 |         0.2885  | 0.7165 | 0.1257  |
| race        | per-group thresholds, equal TPR           | Black              |  1471 |          188 |     0.9089 |         0.1319  | 0.6596 | 0.05456 |
| race        | per-group thresholds, equal TPR           | Other              |   128 |           14 |     0.8594 |         0.1719  | 0.6429 | 0.114   |
| race        | per-group thresholds, equal TPR           | White              | 12455 |         3156 |     0.8511 |         0.1998  | 0.6004 | 0.06388 |
| race        | per-group thresholds, equal positive rate | Amer-Indian-Eskimo |   138 |           21 |     0.7391 |         0.3986  | 0.9524 | 0.2991  |
| race        | per-group thresholds, equal positive rate | Asian-Pac-Islander |   461 |          127 |     0.8178 |         0.2321  | 0.5906 | 0.09581 |
| race        | per-group thresholds, equal positive rate | Black              |  1471 |          188 |     0.8525 |         0.2413  | 0.867  | 0.1496  |
| race        | per-group thresholds, equal positive rate | Other              |   128 |           14 |     0.7891 |         0.3047  | 0.9286 | 0.2281  |
| race        | per-group thresholds, equal positive rate | White              | 12455 |         3156 |     0.8492 |         0.1917  | 0.5808 | 0.05968 |