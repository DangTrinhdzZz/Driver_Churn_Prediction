# Target Label Validation Report (T01.6)

## 1. Overall Summary
- **Total candidate snapshots:** 20,621
- **Valid uncensored snapshots:** 18,888
- **Positive (`target_churn = 1`):** 184 (0.97%)
- **Negative (`target_churn = 0`):** 18,704
- **Right-censored (excluded, `<NA>`):** 1,733

## 2. Monthly Label Distribution
| Month | Total | Positive (1) | Negative (0) | Censored | Churn Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2013-07 | 395 | 5 | 390 | 0 | 1.27% |
| 2013-08 | 1,705 | 18 | 1,687 | 0 | 1.06% |
| 2013-09 | 1,710 | 13 | 1,697 | 0 | 0.76% |
| 2013-10 | 2,136 | 28 | 2,108 | 0 | 1.31% |
| 2013-11 | 1,706 | 15 | 1,691 | 0 | 0.88% |
| 2013-12 | 2,143 | 22 | 2,121 | 0 | 1.03% |
| 2014-01 | 1,715 | 16 | 1,699 | 0 | 0.93% |
| 2014-02 | 1,732 | 8 | 1,724 | 0 | 0.46% |
| 2014-03 | 1,738 | 16 | 1,722 | 0 | 0.92% |
| 2014-04 | 2,173 | 27 | 2,146 | 0 | 1.24% |
| 2014-05 | 1,735 | 16 | 1,719 | 0 | 0.92% |
| 2014-06 | 1,733 | 0 | 0 | 1,733 | 0.00% |

## 3. Random Sample for Manual Verification (seed=42)
| TAXI_ID | Observation Date | Status at t | Streak at t | Max Future 30d Streak | Target |
| ---: | --- | --- | ---: | ---: | ---: |
| 20000941 | 2013-08-20 | active | 12 | 42 | 1 |
| 20000037 | 2013-12-03 | active | 7 | 37 | 1 |
| 20000911 | 2014-02-11 | pending | 20 | 50 | 1 |
| 20000969 | 2014-03-25 | pending | 19 | 35 | 1 |
| 20000160 | 2013-08-27 | active | 0 | 0 | 0 |
| 20000697 | 2013-09-24 | active | 0 | 0 | 0 |
| 20000251 | 2014-01-07 | active | 0 | 1 | 0 |
| 20000578 | 2014-02-25 | active | 0 | 1 | 0 |
