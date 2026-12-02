# 5주차: 순서형 로지스틱(Proportional Odds) 모형 설계
#  (1) 다중공선성 변수 선택  (2) 비례오즈 가정 점검  (3) 그룹별 중첩모형 설계  (4) 최소모형으로 파이프라인 점검
import sys; sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.miscmodels.ordinal_model import OrderedModel
from src.preprocess import preprocess, recode_insurance_history
cjk = [f for f in fm.findSystemFonts() if "CJK" in f or "Nanum" in f or "malgun" in f.lower()]
if cjk: fm.fontManager.addfont(cjk[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=cjk[0]).get_name()
plt.rcParams["axes.unicode_minus"] = False
out = "figures/week05/"

df = pd.read_csv("data/train.csv")
tr, va = train_test_split(df, test_size=0.2, stratify=df.Response, random_state=42)
Xtr, med = preprocess(tr); Xva, _ = preprocess(va, med)
Xva = Xva.reindex(columns=Xtr.columns, fill_value=0)
ytr, yva = tr.Response.values, va.Response.values

def vif(cols):
    A = Xtr[cols].astype(float).assign(const=1.0).values
    return pd.Series([variance_inflation_factor(A, i) for i in range(len(cols))], index=cols)

# ---- (1) 다중공선성: (a) 신체정보 Wt/BMI 선택  (b) 보험이력 공통 블록 확인 후 재코딩
body = ["Ins_Age", "Ht", "Wt", "BMI"]
ih = ["Insurance_History_1","Insurance_History_2","Insurance_History_3","Insurance_History_4",
      "Insurance_History_5","Insurance_History_7","Insurance_History_8","Insurance_History_9"]
rho = {c: spearmanr(Xtr[c], ytr)[0] for c in body}
v_before = vif(body + ih)
# (b) 동시발생 확인: 각 변수의 특정 코드와 _5 결측이 같은 사람에게 몰려 있는가
flags = pd.DataFrame({"IH3=1": tr.Insurance_History_3==1, "IH4=3": tr.Insurance_History_4==3,
    "IH7=3": tr.Insurance_History_7==3, "IH8=2": tr.Insurance_History_8==2,
    "IH9=3": tr.Insurance_History_9==3, "IH5 결측": tr.Insurance_History_5.isna()})
t7a = pd.DataFrame({"해당 인원": flags.sum(), "IH5 결측과 일치율(%)": [round((flags[c]==flags["IH5 결측"]).mean()*100,2) for c in flags]})
print("[표7] 보험이력 공통 블록\n", t7a.to_string()); t7a.to_csv(out + "table7_ih_block.csv", encoding="utf-8-sig")
print("6개 플래그 완전일치 비율:", round((flags.nunique(axis=1)==1).mean()*100, 2), "%")
print("블록 평균 Response:", round(tr.Response[flags["IH5 결측"]].mean(),3), "vs", round(tr.Response[~flags["IH5 결측"]].mean(),3))
Xtr = recode_insurance_history(Xtr); Xva = recode_insurance_history(Xva)
ih_new = ["IH_none","IH1_2","IH2_3","IH4_2","IH7_2","IH9_1","Insurance_History_5"]
sel = ["Ins_Age","Ht","BMI"] + ih_new
v_after = vif(sel)
t8 = pd.concat([v_before.round(2).rename("VIF(변경 전)"), v_after.round(2).rename("VIF(변경 후)")], axis=1)
print("[표8] VIF 변경 전후\n", t8.to_string()); t8.to_csv(out + "table8_vif_before_after.csv", encoding="utf-8-sig")

# ---- (2) 비례오즈 가정 점검: 컷포인트 j마다 이진 로짓 P(Y>j) 적합, 계수가 j에 따라 일정한지 비교
po_vars = ["Ins_Age","Ht","BMI","IH_none","IH1_2","IH2_3"]
Z = (Xtr[po_vars] - Xtr[po_vars].mean()) / Xtr[po_vars].std()
rows = {}
for j in range(1, 8):
    m = sm.Logit((ytr > j).astype(int), sm.add_constant(Z)).fit(disp=0)
    rows[f"Y>{j}"] = m.params[po_vars]
t9 = pd.DataFrame(rows).round(3)
t9["범위(max-min)"] = (t9.max(axis=1) - t9.min(axis=1)).round(3)
t9["부호일관"] = np.where((t9.iloc[:, :7] > 0).all(1) | (t9.iloc[:, :7] < 0).all(1), "O", "X")
print("[표9]\n", t9.to_string()); t9.to_csv(out + "table9_cutpoint_coefs.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8, 4.5))
for v in po_vars: ax.plot(range(1, 8), t9.loc[v].iloc[:7], marker="o", label=v)
ax.axhline(0, color="gray", lw=0.8); ax.set_xlabel("컷포인트 j  (P(Response > j))"); ax.set_ylabel("표준화 계수")
ax.set_title("컷포인트별 이진 로짓 계수 — 수평이면 비례오즈 가정 성립"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(out + "fig4_po_check.png", dpi=150); plt.close(fig)

# ---- (3) 그룹별 중첩모형 설계
def g(prefix): return [c for c in Xtr.columns if c.startswith(prefix)]
groups = {
  "신체정보": ["Ins_Age","Ht","BMI"],
  "보험이력": ih_new,
  "의료이력": g("Medical_History"),
  "가족력": g("Family_Hist"),
  "기타(상품·고용·피보험자·키워드)": g("Product_Info") + g("PI2_") + g("Employment_Info") + g("InsuredInfo") + g("Medical_Keyword"),
}
plan, cum = [], 0
for i, (k, cols) in enumerate(groups.items(), 1):
    cum += len(cols)
    plan.append({"모형": f"M{i}", "추가 그룹": k, "추가 변수 수": len(cols), "누적 변수 수": cum})
t10 = pd.DataFrame(plan); print("[표10]\n", t10.to_string(index=False))
t10.to_csv(out + "table10_nested_plan.csv", index=False, encoding="utf-8-sig")

# ---- (4) 파이프라인 점검: M1(신체정보 3개) 비례오즈 모형 적합 → validation QWK
cols = groups["신체정보"]
mu, sd = Xtr[cols].mean(), Xtr[cols].std()
om = OrderedModel(ytr, (Xtr[cols]-mu)/sd, distr="logit").fit(method="bfgs", disp=0, maxiter=500)
P = np.asarray(om.predict((Xva[cols]-mu)/sd))
pred_argmax = P.argmax(1) + 1
pred_exp = np.clip(np.rint((P * np.arange(1, 9)).sum(1)), 1, 8).astype(int)
q_arg = cohen_kappa_score(yva, pred_argmax, weights="quadratic")
q_exp = cohen_kappa_score(yva, pred_exp, weights="quadratic")
print(om.params.round(3).to_string())
print(f"M1 QWK argmax={q_arg:.4f}, 기댓값반올림={q_exp:.4f}, 수렴={om.mle_retvals['converged']}")
print("argmax 예측 분포:", pd.Series(pred_argmax).value_counts().sort_index().to_dict())
t11 = pd.DataFrame({"예측 규칙": ["최대확률 등급(argmax)", "기댓값 반올림"], "Validation QWK": [round(q_arg,4), round(q_exp,4)]})
t11.to_csv(out + "table11_m1_qwk.csv", index=False, encoding="utf-8-sig")
