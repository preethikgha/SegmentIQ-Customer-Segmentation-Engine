import pandas as pd

df_1 = pd.read_excel("data/online_retail_II.xlsx", sheet_name="Year 2009-2010")
df_2 = pd.read_excel("data/online_retail_II.xlsx", sheet_name="Year 2010-2011")
df = pd.concat([df_1, df_2], ignore_index=True)

df = df.dropna(subset=["Customer ID"])
df = df[~df["Invoice"].astype(str).str.startswith("C")]
df = df[df["Quantity"] > 0]
df = df[df["Price"] > 0]

df["Customer ID"] = df["Customer ID"].astype(int)
df["Revenue"] = df["Quantity"] * df["Price"]

print("Cleaned shape:", df.shape)
print(df.dtypes)
print(df.head())

df.to_csv("data/cleaned.csv", index=False)
print("Saved to data/cleaned.csv")