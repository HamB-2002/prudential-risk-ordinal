# 7주차: 변수 그룹별 기여도 — (1) 순차 추가 우도비 검정 (2) 전체 모형에서 한 그룹씩 제외 (3) 신체정보·보험이력 계수 해석
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import chi2
exec(open("notebooks/week06_fit_models.py", encoding="utf-8").read().split("null = OrdinalLogit()")[0].replace('out = "figures/week06/"', 'out = "figures/week07/"'))
out = "figures/week07/"
t6 = pd.read_csv("figures/week06/table12_m1_m5.csv", encoding="utf-8-sig")
null_llf = json.load(open("figures/week06/meta.json", encoding="utf-8"))["null_llf"]

# (1) 순차 추가: M(k-1) → M(k)
rows = []; prev_llf, prev_k, prev_q = null_llf, 7, None
for i, r in t6.iterrows():
    k = r["변수 수"] + 7; LR = 2 * (r["로그우도"] - prev_llf); df_ = k - prev_k
    rows.append({"단계": f"{'M%d' % i if i else '절편'} → {r['모형']}", "추가 그룹": r["추가 그룹"], "추가 변수": df_,
                 "LR 통계량": round(LR, 1), "p값": "<0.001" if chi2.sf(LR, df_) < 1e-3 else round(chi2.sf(LR, df_), 3),
                 "McFadden R2 증가": round(r["McFadden R2"] - (1 - prev_llf / null_llf), 4),
                 "QWK(경계 조정) 증가": "-" if prev_q is None else round(r["QWK(경계 조정)"] - prev_q, 4)})
    prev_llf, prev_k, prev_q = r["로그우도"], k, r["QWK(경계 조정)"]
t14 = pd.DataFrame(rows); print(t14.to_string(index=False)); t14.to_csv(out + "table14_sequential_lr.csv", index=False, encoding="utf-8-sig")

# (2) 한 그룹씩 제외 (순서 영향 없이 각 그룹의 고유 기여)
allc = sum(groups.values(), [])
full = OrdinalLogit().fit(Ztr[allc], ytr); cf = optimize_cuts(full, Ztr[allc], ytr)
q_full = qwk(yva, full.predict(Zva[allc], "cuts", cf))
rows = []
for gname, gc in groups.items():
    cols = [c for c in allc if c not in gc]
    m = OrdinalLogit().fit(Ztr[cols], ytr); cc = optimize_cuts(m, Ztr[cols], ytr)
    LR = 2 * (full.llf_ - m.llf_)
    rows.append({"제외 그룹": gname, "변수 수": len(gc), "LR 통계량": round(LR, 1), "LR/자유도": round(LR / len(gc), 1),
                 "McFadden R2 감소": round((full.llf_ - m.llf_) / -null_llf, 4),
                 "QWK 감소": round(q_full - qwk(yva, m.predict(Zva[cols], "cuts", cc)), 4)})
    print(rows[-1], flush=True)
t15 = pd.DataFrame(rows).sort_values("LR 통계량", ascending=False)
t15.to_csv(out + "table15_drop_one.csv", index=False, encoding="utf-8-sig"); print("전체 QWK", round(q_full, 4)); print(t15.to_string(index=False))

# (3) 전체 모형에서 신체정보·보험이력 계수 → 1 표준편차 증가 시 오즈비
b = pd.Series(full.beta_, index=allc)
mine = groups["신체정보"] + groups["보험이력"]
t16 = pd.DataFrame({"계수(표준화)": b[mine].round(3), "오즈비": np.exp(b[mine]).round(3)})
t16["방향"] = np.where(b[mine] > 0, "높은 등급(저위험) 쪽", "낮은 등급(고위험) 쪽")
t16.index.name = "변수"; print(t16.to_string()); t16.to_csv(out + "table16_or_body_ih.csv", encoding="utf-8-sig")
top = b.abs().sort_values(ascending=False).head(10).index
t17 = pd.DataFrame({"그룹": [next(g for g, v in groups.items() if c in v) for c in top], "계수(표준화)": b[top].round(3),
                    "오즈비": np.exp(b[top]).round(3)}); t17.index.name = "변수"
print(t17.to_string()); t17.to_csv(out + "table17_top10_coef.csv", encoding="utf-8-sig")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cjk = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cjk: fm.fontManager.addfont(cjk[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cjk[0]).get_name()
d = t15.set_index("제외 그룹")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].barh(d.index[::-1], d["LR 통계량"][::-1], color="#4C72B0"); axes[0].set_title("제외 시 LR 통계량 (적합도 손실)")
axes[1].barh(d.index[::-1], d["QWK 감소"][::-1], color="#C44E52"); axes[1].set_title("제외 시 Validation QWK 감소")
for ax in axes: ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(out + "fig6_drop_one.png", dpi=150)
print("done")
