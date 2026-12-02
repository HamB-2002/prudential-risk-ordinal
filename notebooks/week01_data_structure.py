# 1주차: 데이터 구조·변수 그룹 검토
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("data/train.csv")
print("shape:", df.shape)

groups = {
    "상품정보": [c for c in df.columns if c.startswith("Product_Info_")],
    "신체정보": ["Ins_Age", "Ht", "Wt", "BMI"],
    "고용정보": [c for c in df.columns if c.startswith("Employment_Info_")],
    "피보험자정보": [c for c in df.columns if c.startswith("InsuredInfo_")],
    "보험이력": [c for c in df.columns if c.startswith("Insurance_History_")],
    "가족력": [c for c in df.columns if c.startswith("Family_Hist_")],
    "의료이력": [c for c in df.columns if c.startswith("Medical_History_")],
    "의료키워드": [c for c in df.columns if c.startswith("Medical_Keyword_")],
}
rows = []
for g, cols in groups.items():
    sub = df[cols]
    rows.append({"그룹": g, "변수수": len(cols),
                 "문자형": int((sub.dtypes == object).sum()),
                 "결측있는변수": int((sub.isna().sum() > 0).sum()),
                 "그룹평균결측률(%)": round(sub.isna().mean().mean() * 100, 2)})
t1 = pd.DataFrame(rows)
print(t1.to_string(index=False))
print("그룹 합계:", t1["변수수"].sum(), "+ Id, Response =", t1["변수수"].sum() + 2)
t1.to_csv("figures/week01/table1_variable_groups.csv", index=False, encoding="utf-8-sig")

resp = df["Response"].value_counts().sort_index()
resp_pct = (resp / len(df) * 100).round(2)
print(pd.DataFrame({"n": resp, "pct": resp_pct}).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(resp.index.astype(str), resp.values, color="#4C72B0")
for x, (n, p) in enumerate(zip(resp.values, resp_pct.values)):
    ax.text(x, n, f"{p}%", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("Response (risk level)"); ax.set_ylabel("count")
ax.set_title("Figure 1. Response distribution (train, n=59,381)")
fig.tight_layout(); fig.savefig("figures/week01/fig1_response_dist.png", dpi=150)
