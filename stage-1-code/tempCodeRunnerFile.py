stats_summary = (
  df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
)
stats_summary["skewness"] = df[numeric_cols].skew()

print("=== TABELA STATYSTYK OPISOWYCH (CAŁY ZBIÓR) ===")
print(stats_summary.round(2))