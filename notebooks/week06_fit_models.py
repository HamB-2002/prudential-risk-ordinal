# 6주차: 비례오즈 모형 M1~M5 적합, 예측 규칙 비교
import sys, json, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocess import preprocess, recode_insurance_history
from src.ordinal import OrdinalLogit, qwk, optimize_cuts
out = "figures/week06/"

df = pd.read_csv("data/train.csv")
tr, va = train_test_split(df, test_size=0.2, stratify=df.Response, random_state=42)
Xtr, med = preprocess(tr); Xva, _ = preprocess(va, med)
Xva = Xva.reindex(columns=Xtr.columns, fill_value=0)
Xtr = recode_insurance_history(Xtr).drop(columns=["Wt"]); Xva = recode_insurance_history(Xva).drop(columns=["Wt"])
ytr, yva = tr.Response.values, va.Response.values

# 3수준 범주 코드(의료이력 등 34개)는 숫자 대신 더미로 (5주차 보험이력과 같은 원칙)
nu = Xtr.nunique()
cat3 = [c for c in Xtr.columns if 3 <= nu[c] <= 5 and Xtr[c].dtype != float]
# 주의: validation에 어떤 수준이 아예 없으면 drop_first가 다른 수준을 지움 → train 기준 범주를 고정
for c in cat3:
    cats = sorted(Xtr[c].unique())
    Xtr[c] = pd.Categorical(Xtr[c], categories=cats); Xva[c] = pd.Categorical(Xva[c], categories=cats)
Xtr = pd.get_dummies(Xtr, columns=cat3, drop_first=True, dtype=int)
Xva = pd.get_dummies(Xva, columns=cat3, drop_first=True, dtype=int).reindex(columns=Xtr.columns, fill_value=0)
keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1 and Xtr[c].sum() >= 5 if True]
Xtr, Xva = Xtr[keep], Xva[keep]
mu, sd = Xtr.mean(), Xtr.std()
Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
print("더미화한 3수준 변수:", len(cat3), "| 최종 설명변수:", Xtr.shape[1])

def base(c): return c.split("_na")[0]
def g(*pre): return [c for c in Xtr.columns if c.startswith(pre)]
groups = {
  "신체정보": ["Ins_Age", "Ht", "BMI"],
  "보험이력": [c for c in Xtr.columns if c.startswith(("IH", "Insurance_History"))],
  "의료이력": g("Medical_History"),
  "가족력": g("Family_Hist"),
  "기타": g("Product_Info", "PI2_", "Employment_Info", "InsuredInfo", "Medical_Keyword"),
}
assert sum(len(v) for v in groups.values()) == Xtr.shape[1], "그룹 누락"
json.dump(groups, open(out + "groups.json", "w", encoding="utf-8"), ensure_ascii=False)

null = OrdinalLogit().fit(np.zeros((len(ytr), 0)), ytr)   # 절편(임계값)만 있는 모형
rows, cols, coefs = [], [], {}
for i, (gname, gc) in enumerate(groups.items(), 1):
    cols = cols + gc; t0 = time.time()
    m = OrdinalLogit().fit(Ztr[cols], ytr)
    cuts = optimize_cuts(m, Ztr[cols], ytr)
    r = {"모형": f"M{i}", "추가 그룹": gname, "변수 수": len(cols), "수렴": "O" if m.converged_ else "X",
         "로그우도": round(m.llf_, 1), "AIC": round(m.aic_, 1), "McFadden R2": round(1 - m.llf_ / null.llf_, 4),
         "QWK(argmax)": round(qwk(yva, m.predict(Zva[cols])), 4),
         "QWK(기댓값)": round(qwk(yva, m.predict(Zva[cols], "expect")), 4),
         "QWK(경계 조정)": round(qwk(yva, m.predict(Zva[cols], "cuts", cuts)), 4),
         "train QWK(기댓값/경계)": f'{qwk(ytr, m.predict(Ztr[cols], "expect")):.3f}/{qwk(ytr, m.predict(Ztr[cols], "cuts", cuts)):.3f}',
         "초": round(time.time() - t0, 1)}
    rows.append(r); print(r, flush=True)
    coefs[f"M{i}"] = pd.Series(m.beta_, index=cols)
    if i == 5:
        pa = m.predict(Zva[cols]); pc = m.predict(Zva[cols], "cuts", cuts)
        dist = pd.DataFrame({"실제": pd.Series(yva).value_counts().sort_index(),
                             "argmax": pd.Series(pa).value_counts().reindex(range(1, 9), fill_value=0),
                             "경계 조정": pd.Series(pc).value_counts().reindex(range(1, 9), fill_value=0)}).fillna(0).astype(int)
        dist.index.name = "등급"; dist.to_csv(out + "table13_pred_dist_m5.csv", encoding="utf-8-sig"); print(dist)
        np.save(out + "m5_cuts.npy", cuts)
t = pd.DataFrame(rows); t.to_csv(out + "table12_m1_m5.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(coefs).to_csv(out + "coefs_m1_m5.csv", encoding="utf-8-sig")
json.dump({"null_llf": null.llf_, "n_train": int(len(ytr)), "n_valid": int(len(yva)), "cat3": cat3},
          open(out + "meta.json", "w", encoding="utf-8"), ensure_ascii=False)
print("done")

# [그림 5] 모형별 validation QWK (예측 규칙별)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cjk = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cjk: fm.fontManager.addfont(cjk[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cjk[0]).get_name()
fig, ax = plt.subplots(figsize=(7, 4))
for col, mk in [("QWK(argmax)", "o"), ("QWK(기댓값)", "s"), ("QWK(경계 조정)", "^")]:
    ax.plot(t["모형"], t[col], marker=mk, label=col.replace("QWK", "").strip("()"))
ax.set_ylabel("Validation QWK"); ax.set_ylim(0.25, 0.65); ax.grid(alpha=0.3); ax.legend()
ax.set_title("모형별 Validation QWK")
fig.tight_layout(); fig.savefig(out + "fig5_qwk_by_model.png", dpi=150)
