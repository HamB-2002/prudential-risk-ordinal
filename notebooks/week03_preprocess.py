# 3주차: 전처리 파이프라인 적용·점검
import sys; sys.path.insert(0, ".")
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.preprocess import preprocess
df = pd.read_csv("data/train.csv")
tr, va = train_test_split(df, test_size=0.2, stratify=df.Response, random_state=42)
Xtr, med = preprocess(tr); Xva, _ = preprocess(va, med)
Xva = Xva.reindex(columns=Xtr.columns, fill_value=0)
print("원본 변수:", df.shape[1] - 2, "→ 전처리 후:", Xtr.shape[1])
print("train/valid:", Xtr.shape[0], Xva.shape[0], "| 남은 결측:", int(Xtr.isna().sum().sum()), int(Xva.isna().sum().sum()))
print("Response 비율 차(최대, %p):", round((tr.Response.value_counts(normalize=True) - va.Response.value_counts(normalize=True)).abs().max()*100, 3))
const = [c for c in Xtr.columns if Xtr[c].nunique() <= 1]
print("상수열:", const)
# [표 6] 신체정보·보험이력 VIF
cols = ["Ins_Age", "Ht", "Wt", "BMI"] + [c for c in Xtr.columns if c.startswith("Insurance_History_") and not c.endswith("_na")]
A = Xtr[cols].astype(float).assign(const=1.0).values
vif = pd.Series([variance_inflation_factor(A, i) for i in range(len(cols))], index=cols).round(2)
print("[표6] VIF\n", vif.sort_values(ascending=False).to_string())
vif.rename("VIF").to_csv("figures/week03/table6_vif.csv", encoding="utf-8-sig")
# 높은 상관쌍
C = Xtr[cols].corr().abs(); pairs = C.where(np.triu(np.ones(C.shape), 1).astype(bool)).stack()
print("|r|>0.7 쌍:\n", pairs[pairs > 0.7].round(3).to_string())
