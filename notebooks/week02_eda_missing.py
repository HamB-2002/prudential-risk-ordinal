# 2주차: 신체정보·보험이력 EDA, 결측 패턴
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kruskal
df = pd.read_csv("data/train.csv")
out = "figures/week02/"

# [표 2] 신체정보 기술통계 + Response와의 Spearman 상관
body = ["Ins_Age", "Ht", "Wt", "BMI"]
t2 = df[body].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
t2["spearman_rho"] = [round(spearmanr(df[c], df["Response"])[0], 3) for c in body]
print("[표2]\n", t2.to_string())
t2.to_csv(out + "table2_body_stats.csv", encoding="utf-8-sig")

# [그림 2] Response별 신체정보 박스플롯
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, c in zip(axes, body):
    ax.boxplot([df.loc[df.Response == r, c] for r in range(1, 9)], labels=range(1, 9), showfliers=False)
    ax.set_title(c); ax.set_xlabel("Response")
fig.suptitle("Figure 2. Body variables by Response"); fig.tight_layout()
fig.savefig(out + "fig2_body_by_response.png", dpi=150)

# [표 3] 보험이력 변수: 고유값 수, 결측률, Kruskal-Wallis
ih = [c for c in df.columns if c.startswith("Insurance_History_")]
rows = []
for c in ih:
    s = df[c]
    grp = [df.loc[(df.Response == r) & s.notna(), c] for r in range(1, 9)]
    rows.append({"var": c, "n_unique": s.nunique(), "missing_%": round(s.isna().mean() * 100, 2),
                 "spearman_rho": round(spearmanr(s, df.Response, nan_policy="omit")[0], 3),
                 "KW_H": round(kruskal(*grp)[0], 1)})
t3 = pd.DataFrame(rows); print("[표3]\n", t3.to_string(index=False))
t3.to_csv(out + "table3_insurance_history.csv", index=False, encoding="utf-8-sig")

# [표 4] 결측 변수 전체 목록
miss = df.isna().mean().mul(100).round(2)
miss = miss[miss > 0].sort_values(ascending=False)
print("[표4]\n", miss.to_string())
miss.rename("missing_%").to_csv(out + "table4_missing_vars.csv", encoding="utf-8-sig")

# [그림 3] 결측률 막대
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(miss.index[::-1], miss.values[::-1], color="#C44E52")
ax.axvline(50, ls="--", c="gray"); ax.set_xlabel("missing (%)")
ax.set_title("Figure 3. Missing rate by variable"); fig.tight_layout()
fig.savefig(out + "fig3_missing_rate.png", dpi=150)

# [표 5] 결측 여부에 따른 평균 Response (결측이 정보인지 확인)
rows = []
for c in miss.index:
    m = df[c].isna()
    rows.append({"var": c, "resp_mean_missing": round(df.loc[m, "Response"].mean(), 2),
                 "resp_mean_observed": round(df.loc[~m, "Response"].mean(), 2)})
t5 = pd.DataFrame(rows); t5["diff"] = (t5.resp_mean_missing - t5.resp_mean_observed).round(2)
print("[표5]\n", t5.to_string(index=False))
t5.to_csv(out + "table5_missing_vs_response.csv", index=False, encoding="utf-8-sig")

# 결측 동시발생: Family_Hist_2~5
fh = df[["Family_Hist_2", "Family_Hist_3", "Family_Hist_4", "Family_Hist_5"]].isna()
print("Family_Hist 2~5 결측 패턴 상위:\n", fh.value_counts().head(6).to_string())
