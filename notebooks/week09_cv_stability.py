# 9주차: 최종 모형(M5, 비례오즈, 기준=최빈 수준) 5-fold 교차검증 — QWK와 그룹 기여도의 안정성
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
src = open("notebooks/week08_reference_ppo.py", encoding="utf-8").read().split("# ---- (1)")[0]
exec(src.replace('out = "figures/week08/"', 'out = "figures/week09/"'))
out = "figures/week09/"
allc = sum(groups.values(), [])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
import os
rows = pd.read_csv(out + "cv_raw.csv", encoding="utf-8-sig").to_dict("records") if os.path.exists(out + "cv_raw.csv") else []
done_f = {r["fold"] for r in rows}   # 중간에 끊겨도 끝난 fold는 건너뜀
for k, (a, v) in enumerate(skf.split(Ztr, ytr), 1):
    if k in done_f: continue
    Xa, Xv, ya, yv = Ztr.iloc[a], Ztr.iloc[v], ytr[a], ytr[v]
    m = OrdinalLogit().fit(Xa[allc], ya)
    sa, sv = m.proba(Xa[allc]) @ EV, m.proba(Xv[allc]) @ EV; c = cuts_on(sa, ya)
    r = {"fold": k, "argmax": qwk(yv, m.predict(Xv[allc])), "기댓값": qwk(yv, m.predict(Xv[allc], "expect")),
         "경계 조정": qwk(yv, np.digitize(sv, c) + 1)}
    for gname, gc in groups.items():
        cols = [x for x in allc if x not in gc]
        mg = OrdinalLogit().fit(Xa[cols], ya)
        cg = cuts_on(mg.proba(Xa[cols]) @ EV, ya)
        r[f"{gname} 제외 QWK 감소"] = r["경계 조정"] - qwk(yv, np.digitize(mg.proba(Xv[cols]) @ EV, cg) + 1)
    rows.append(r); print({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out + "cv_raw.csv", index=False, encoding="utf-8-sig")
d = pd.DataFrame(rows).set_index("fold")
t22 = pd.DataFrame({"평균": d.mean().round(4), "표준편차": d.std().round(4), "최소": d.min().round(4), "최대": d.max().round(4)})
t22.index.name = "지표"; t22.to_csv(out + "table22_cv_summary.csv", encoding="utf-8-sig"); print(t22)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cj = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cj: fm.fontManager.addfont(cj[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cj[0]).get_name()
gc = [c for c in d.columns if c.endswith("QWK 감소")]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.boxplot([d[c] for c in gc], labels=[c.replace(" 제외 QWK 감소", "") for c in gc], vert=False)
ax.set_xlabel("그룹 제외 시 QWK 감소 (5-fold)"); ax.grid(axis="x", alpha=0.3); ax.set_title("교차검증 fold별 그룹 기여도")
fig.tight_layout(); fig.savefig(out + "fig8_cv_contribution.png", dpi=150)
print("done")
