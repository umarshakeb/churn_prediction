# Exploratory Data Analysis (EDA) Summary

- **Total Rows:** 440,832
- **Total Columns:** 12

## 1. Target Balance (`Churn`)
|   Churn |   Count |   Percentage (%) |
|--------:|--------:|-----------------:|
|       1 |  249999 |            56.71 |
|       0 |  190833 |            43.29 |

## 2. Feature Means: Retained (0) vs. Churned (1)
|                  |    0.0 |    1.0 |
|:-----------------|-------:|-------:|
| Age              |  36.26 |  41.75 |
| Tenure           |  32.28 |  30.47 |
| Usage Frequency  |  16.26 |  15.46 |
| Support Calls    |   1.59 |   5.14 |
| Payment Delay    |  10.02 |  15.22 |
| Total Spend      | 749.95 | 541.29 |
| Last Interaction |  13.01 |  15.6  |

## 3. Linear Correlation with Churn
|                  |   Correlation |
|:-----------------|--------------:|
| Churn            |         1     |
| Support Calls    |         0.574 |
| Payment Delay    |         0.312 |
| Age              |         0.218 |
| Last Interaction |         0.15  |
| Usage Frequency  |        -0.046 |
| Tenure           |        -0.052 |
| Total Spend      |        -0.429 |

## 4. Churn Rate by Category

### Gender
| Gender   |   Count |   Churn_Pct |
|:---------|--------:|------------:|
| Female   |  190580 |       66.67 |
| Male     |  250252 |       49.13 |

### Subscription Type
| Subscription Type   |   Count |   Churn_Pct |
|:--------------------|--------:|------------:|
| Basic               |  143026 |       58.18 |
| Premium             |  148678 |       55.94 |
| Standard            |  149128 |       56.07 |

### Contract Length
| Contract Length   |   Count |   Churn_Pct |
|:------------------|--------:|------------:|
| Annual            |  177198 |       46.08 |
| Monthly           |   87104 |      100    |
| Quarterly         |  176530 |       46.03 |