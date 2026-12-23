import pandas as pd

def add_engineered_features(df):
    d = df.copy()
    d['spend_per_tenure'] = d['Total Spend'] /(d['Tenure'] + 1)
    d['support_calls_per_tenure'] = d['Support Calls']/(d['Tenure'] + 1)
    d['spend_per_usage'] = d['Total Spend']/(d['Usage Frequency'] + 1)
    d['friction_score'] = d['Support Calls'] * d['Payment Delay']
    d['is_monthly_contract'] = (d['Contract Length'] =='Monthly').astype(int)
    d['high_support_calls'] = (d['Support Calls'] >= 4).astype(int)
    return d