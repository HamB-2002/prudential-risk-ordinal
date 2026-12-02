# 8주차: (1) 범주 더미의 기준 수준을 최빈값으로 변경  (2) 부분 비례오즈 모형으로 비례오즈 가정 위반 변수 처리
import sys, json, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import chi2
hdr = open("notebooks/week06_fit_models.py", encoding="utf-8").read().split("null = OrdinalLogit()")[0]
old = 'Xtr = pd.get_dummies(Xtr, columns=cat3, drop_first=True, dtype=int)\nXva = pd.get_dummies(Xva, columns=cat3, drop_first=True, dtype=int).reindex(columns=Xtr.columns, fill_value=0)'
assert old in hdr
new = '''REF = {c: Xtr[c].value_counts().idxmax() for c in cat3}          # 기준 수준 = train 최빈값
Xtr = pd.get_dummies(Xtr, columns=cat3, dtype=int); Xva = pd.get_dummies(Xva, columns=cat3, dtype=int)
Xtr = Xtr.drop(columns=[f"{c}_{REF[c]}" for c in cat3]); Xva = Xva.reindex(columns=Xtr.columns, fill_value=0)'''
exec(hdr.replace(old, new).replace('out = "figures/week06/"', 'out = "figures/week08/"'))
out = "figures/week08/"
from src.ordinal import PartialOrdinalLogit
null_llf = json.load(open("figures/week06/meta.json", encoding="utf-8"))["null_llf"]
allc = sum(groups.values(), [])

def cuts_on(s, y, K=8, passes=4):
    """임의의 점수 s(예: 기댓값 등급) 위에서 등급 경계 7개를 QWK 최대로 조정"""
    c = np.quantile(s, np.cumsum(np.bincount(y, minlength=K+1)[1:])[:-1] / len(y))
    grid = np.quantile(s, np.linspace(0.005, 0.995, 199)); best = qwk(y, np.digitize(s, c) + 1)
    for _ in range(passes):
        for j in range(K-1):
            lo = c[j-1] if j else -np.inf; hi = c[j+1] if j < K-2 else np.inf
            for v in grid[(grid > lo) & (grid < hi)]:
                cc = c.copy(); cc[j] = v; q = qwk(y, np.digitize(s, cc) + 1)
                if q > best: best, c = q, cc
    return c
EV = np.arange(1, 9)

# ---- (1) 기준 수준 변경 후 전체 모형 재적합
full = OrdinalLogit().fit(Ztr[allc], ytr)
s_tr, s_va = full.proba(Ztr[allc]) @ EV, full.proba(Zva[allc]) @ EV
c_full = cuts_on(s_tr, ytr); q_full = qwk(yva, np.digitize(s_va, c_full) + 1)
print(f"기준 변경 후 M5: 로그우도 {full.llf_:.1f}, 변수 {len(allc)}, QWK(경계 조정) {q_full:.4f}")
old_coef = pd.read_csv("figures/week06/coefs_m1_m5.csv", encoding="utf-8-sig", index_col=0)["M5"].dropna()
b = pd.Series(full.beta_, index=allc)
mh26 = pd.DataFrame({"변경 전 (기준=수준1, 3명)": old_coef.filter(like="Medical_History_26_").round(3),
                     "변경 후 (기준=최빈 수준)": b.filter(like="Medical_History_26_").round(3)})
print(mh26)
lv = Xtr.filter(like="Medical_History_26").sum()
t18 = pd.DataFrame({"항목": ["로그우도", "QWK(경계 조정)", "Medical_History_26 기준 수준", "Medical_History_26 계수"],
    "변경 전 (6~7주차)": [-73060.2, 0.6023, "1 (train 3명)", "수준2 0.992 / 수준3 1.544"],
    "변경 후": [round(full.llf_, 1), round(q_full, 4), f"{REF['Medical_History_26']} (train 최빈)",
              " / ".join(f"{k.split('_')[-1]}: {v:.3f}" for k, v in b.filter(like='Medical_History_26_').items())]})
t18.to_csv(out + "table18_reference_change.csv", index=False, encoding="utf-8-sig"); print(t18.to_string(index=False))
top = b.abs().sort_values(ascending=False).head(10).index
t19 = pd.DataFrame({"그룹": [next(g for g, v in groups.items() if c in v) for c in top], "계수(표준화)": b[top].round(3), "오즈비": np.exp(b[top]).round(3)})
t19.index.name = "변수"; t19.to_csv(out + "table19_top10_newref.csv", encoding="utf-8-sig"); print(t19)
json.dump({k: int(v) for k, v in REF.items()}, open(out + "reference_levels.json", "w"), ensure_ascii=False)

# ---- (2) 부분 비례오즈: 신체정보 변수 하나씩 경계별 계수 허용
rows, G = [], {}
for v in ["BMI", "Ins_Age", "Ht"]:
    rest = [c for c in allc if c != v]; t0 = time.time()
    m = PartialOrdinalLogit().fit(Ztr[rest], Ztr[[v]], ytr, init=(b[rest].values, [b[v]], full.theta_))
    LR = 2 * (m.llf_ - full.llf_)
    Ptr, Pva = m.proba_pp(Ztr[rest], Ztr[[v]]), m.proba_pp(Zva[rest], Zva[[v]])
    neg = int((Ptr < -1e-9).any(1).sum() + (Pva < -1e-9).any(1).sum())
    c = cuts_on(np.clip(Ptr, 0, None) @ EV, ytr); q = qwk(yva, np.digitize(np.clip(Pva, 0, None) @ EV, c) + 1)
    rows.append({"경계별 계수 허용 변수": v, "LR 통계량(자유도 6)": round(LR, 1),
                 "p값": "<0.001" if chi2.sf(LR, 6) < 1e-3 else round(chi2.sf(LR, 6), 3),
                 "AIC 변화": round(m.aic_ - full.aic_, 1), "QWK(경계 조정)": round(q, 4), "QWK 변화": round(q - q_full, 4),
                 "확률<0 관측치": neg, "수렴": "O" if m.converged_ else "X"})
    G[v] = m.G_[:, 0]; print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
t20 = pd.DataFrame(rows); t20.to_csv(out + "table20_partial_po.csv", index=False, encoding="utf-8-sig")
t21 = pd.DataFrame({f"Y>{j}": [round(G[v][j-1], 3) for v in G] for j in range(1, 8)}, index=list(G))
t21["비례오즈 모형"] = [round(b[v], 3) for v in G]; t21.index.name = "변수"
t21.to_csv(out + "table21_ppo_coefs.csv", encoding="utf-8-sig"); print(t21)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cj = [f for f in fm.findSystemFonts() if "NotoSansCJK-Regular" in f or "Nanum" in f]
if cj: fm.fontManager.addfont(cj[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cj[0]).get_name()
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7, 4))
for v, col in zip(G, ["#2a7f3f", "#1f5fa8", "#c9772b"]):
    ax.plot(range(1, 8), G[v], marker="o", color=col, label=f"{v} (부분 비례오즈)")
    ax.axhline(b[v], color=col, ls="--", lw=1)
ax.axhline(0, color="gray", lw=0.6); ax.set_xlabel("등급 경계 j  (Y > j)"); ax.set_ylabel("표준화 계수")
ax.set_title("경계별 계수 (점선: 비례오즈 모형의 공통 계수)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "fig7_ppo_coefs.png", dpi=150)
print("done")
