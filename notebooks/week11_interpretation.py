# 11주차: 최종 모형 해석 — (1) 주요 계수의 95% 신뢰구간  (2) BMI·나이·보험이력 수준별 평균 예측 확률
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import norm
src = open("notebooks/week08_reference_ppo.py", encoding="utf-8").read().split("# ---- (1)")[0]
exec(src.replace('out = "figures/week08/"', 'out = "figures/week11/"'))
out = "figures/week11/"
allc = sum(groups.values(), [])
m = OrdinalLogit().fit(Ztr[allc], ytr)
X = Ztr[allc].values.astype(float); p = X.shape[1]
w = np.concatenate([m.beta_, [m.theta_[0]], np.log(np.diff(m.theta_))])
grad = lambda ww: m._nll(ww, X, ytr)[1]
H = np.zeros((len(w), len(w))); h = 1e-4
for i in range(len(w)):                                   # 해석적 기울기의 중앙차분으로 헤시안
    e = np.zeros(len(w)); e[i] = h; H[:, i] = (grad(w + e) - grad(w - e)) / (2 * h)
H = (H + H.T) / 2; se = np.sqrt(np.diag(np.linalg.inv(H)))[:p]
b = pd.Series(m.beta_, index=allc); s = pd.Series(se, index=allc)
key = ["BMI", "Ins_Age", "Ht", "IH_none", "IH1_2", "IH2_3", "Medical_History_26_2", "Medical_History_15", "Medical_History_4", "Medical_History_23_1", "Medical_Keyword_3"]
t27 = pd.DataFrame({"그룹": [next(g for g, v in groups.items() if c in v) for c in key], "계수": b[key].round(3), "표준오차": s[key].round(3),
    "오즈비": np.exp(b[key]).round(3), "95% 하한": np.exp(b[key] - 1.96 * s[key]).round(3), "95% 상한": np.exp(b[key] + 1.96 * s[key]).round(3),
    "p값": [("<0.001" if v < 1e-3 else round(v, 3)) for v in 2 * norm.sf(np.abs(b[key] / s[key]))]})
t27.index.name = "변수"; print(t27.to_string()); t27.to_csv(out + "table27_or_ci.csv", encoding="utf-8-sig")
print("유의(p<0.05) 계수 비율:", round((2 * norm.sf(np.abs(b / s)) < 0.05).mean(), 3), "/ 전체", len(b))

# (2) 검증 데이터 전원의 값을 특정 수준으로 바꿨을 때 평균 예측 확률 (나머지 변수는 실제 값 유지)
V = Zva[allc].copy(); raw = va.copy()
def scenario(col, raw_vals, labels):
    rows = []
    for lab, rv in zip(labels, raw_vals):
        Vs = V.copy(); Vs[col] = (rv - mu[col]) / sd[col]; P = m.proba(Vs)
        rows.append({"변수": col, "수준": lab, "P(8등급)": P[:, 7].mean(), "P(1~2등급)": P[:, :2].sum(1).mean(), "기댓값 등급": (P @ EV).mean()})
    return rows
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
rows = scenario("BMI", Xtr["BMI"].quantile(qs).values, [f"{int(q*100)}% 분위" for q in qs])
rows += scenario("Ins_Age", Xtr["Ins_Age"].quantile(qs).values, [f"{int(q*100)}% 분위" for q in qs])
rows += scenario("IH_none", [0, 1], ["보험이력 있음", "보험이력 없음"])
t28 = pd.DataFrame(rows).round(3); print(t28.to_string(index=False)); t28.to_csv(out + "table28_scenarios.csv", index=False, encoding="utf-8-sig")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cj = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cj: fm.fontManager.addfont(cj[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cj[0]).get_name()
grid = np.linspace(Xtr["BMI"].quantile(0.02), Xtr["BMI"].quantile(0.98), 25)
curves = pd.DataFrame(scenario("BMI", grid, grid))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curves["수준"], curves["P(8등급)"], label="P(8등급, 최저위험)", color="#1f5fa8")
ax.plot(curves["수준"], curves["P(1~2등급)"], label="P(1~2등급, 고위험)", color="#c0392b")
for q in [0.25, 0.5, 0.75]: ax.axvline(Xtr["BMI"].quantile(q), color="gray", ls=":", lw=0.8)
ax.set_xlabel("BMI (정규화 값, 점선: 25·50·75% 분위)"); ax.set_ylabel("검증 데이터 평균 예측 확률")
ax.set_title("BMI 수준별 평균 예측 확률 (다른 변수는 실제 값 유지)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "fig10_bmi_effect.png", dpi=150)
print("done")
