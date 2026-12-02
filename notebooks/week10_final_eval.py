# 10주차: 최종 모형(비례오즈, 144개 변수) 검증 데이터 성능 상세
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
src = open("notebooks/week08_reference_ppo.py", encoding="utf-8").read().split("# ---- (1)")[0]
exec(src.replace('out = "figures/week08/"', 'out = "figures/week10/"'))
out = "figures/week10/"
allc = sum(groups.values(), [])
m = OrdinalLogit().fit(Ztr[allc], ytr)
s_tr, s_va = m.proba(Ztr[allc]) @ EV, m.proba(Zva[allc]) @ EV
c = cuts_on(s_tr, ytr); np.save(out + "final_cuts.npy", c)
preds = {"최대확률 등급": m.predict(Zva[allc]), "기댓값 반올림": m.predict(Zva[allc], "expect"), "경계 조정": np.digitize(s_va, c) + 1}
cv = pd.read_csv("figures/week09/table22_cv_summary.csv", encoding="utf-8-sig", index_col=0)
rows = []
for k, p in preds.items():
    rows.append({"예측 규칙": k, "Validation QWK": round(qwk(yva, p), 4), "정확도": round((p == yva).mean(), 4),
                 "±1등급 이내": round((np.abs(p - yva) <= 1).mean(), 4), "평균 절대 등급 오차": round(np.abs(p - yva).mean(), 3),
                 "예측된 등급 수": len(np.unique(p))})
t23 = pd.DataFrame(rows); t23.to_csv(out + "table23_rules.csv", index=False, encoding="utf-8-sig"); print(t23.to_string(index=False))
p = preds["경계 조정"]
cm = confusion_matrix(yva, p, labels=range(1, 9))
pd.DataFrame(cm, index=[f"실제 {i}" for i in range(1, 9)], columns=[f"예측 {i}" for i in range(1, 9)]).to_csv(out + "table24_confusion.csv", encoding="utf-8-sig")
t25 = pd.DataFrame({"등급": range(1, 9), "실제 인원": cm.sum(1), "예측 인원": cm.sum(0),
                    "재현율": (np.diag(cm) / cm.sum(1)).round(3), "정밀도": (np.diag(cm) / np.maximum(cm.sum(0), 1)).round(3),
                    "±1등급 이내 비율": [round(cm[i, max(0, i-1):i+2].sum() / cm[i].sum(), 3) for i in range(8)]})
t25.to_csv(out + "table25_by_grade.csv", index=False, encoding="utf-8-sig"); print(t25.to_string(index=False))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cj = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cj: fm.fontManager.addfont(cj[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cj[0]).get_name()
r = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(r, cmap="Blues", vmin=0, vmax=0.8)
for i in range(8):
    for j in range(8): ax.text(j, i, f"{r[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if r[i, j] > 0.45 else "black")
ax.set_xticks(range(8), range(1, 9)); ax.set_yticks(range(8), range(1, 9)); ax.set_xlabel("예측 등급"); ax.set_ylabel("실제 등급")
ax.set_title("혼동행렬 (행 기준 비율, 경계 조정)"); fig.colorbar(im, shrink=0.8); fig.tight_layout(); fig.savefig(out + "fig9_confusion.png", dpi=150)
print("done")
