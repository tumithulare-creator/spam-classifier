import pandas as pd

df = pd.read_csv("SMSSpamCollection/SMSSpamCollection", sep="\t", names=["label", "message"], quoting=3)
df["length"] = df["message"].str.len()

print(df.head())
print(df["label"].value_counts())
print(df.groupby("label")["length"].mean())