import pandas as pd

in_xlsx = "gold_label_test.xlsx"
out_csv = "gold_label_test_labeled.csv"

df = pd.read_excel(in_xlsx)
df.to_csv(out_csv, index=False, encoding="utf-8-sig")

print("已导出：", out_csv)
