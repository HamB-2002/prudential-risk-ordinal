# 13주차: 재현성 점검 — 데이터부터 다시 실행해 기존 결과와 비교, 모든 스크립트 문법 점검
import sys, glob, py_compile, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
src = open("notebooks/week08_reference_ppo.py", encoding="utf-8").read().split("# ---- (1)")[0]
exec(src.replace('out = "figures/week08/"', 'out = "figures/week13/"'))
out = "figures/week13/"
allc = sum(groups.values(), [])
m1 = OrdinalLogit().fit(Ztr[["Ins_Age", "Ht", "BMI"]], ytr)
m = OrdinalLogit().fit(Ztr[allc], ytr)
c = cuts_on(m.proba(Ztr[allc]) @ EV, ytr)
q = qwk(yva, np.digitize(m.proba(Zva[allc]) @ EV, c) + 1)
t23 = pd.read_csv("figures/week10/table23_rules.csv", encoding="utf-8-sig").set_index("예측 규칙")
t27 = pd.read_csv("figures/week11/table27_or_ci.csv", encoding="utf-8-sig").set_index("변수")
checks = [
    ("train / validation 인원", "47,504 / 11,877", f"{len(ytr):,} / {len(yva):,}"),
    ("최종 설명변수 수", "144", str(len(allc))),
    ("M1(신체정보) QWK, 최대확률 등급", "0.3046 (5·6주차)", f"{qwk(yva, m1.predict(Zva[['Ins_Age','Ht','BMI']])):.4f}"),
    ("최종 모형 로그우도", "-73063.0 (8주차)", f"{m.llf_:.1f}"),
    ("최종 모형 QWK, 기댓값 반올림", f"{t23.loc['기댓값 반올림', 'Validation QWK']} (10주차)", f"{qwk(yva, m.predict(Zva[allc], 'expect')):.4f}"),
    ("최종 모형 QWK, 경계 조정", f"{t23.loc['경계 조정', 'Validation QWK']} (10주차)", f"{q:.4f}"),
    ("BMI 오즈비", f"{t27.loc['BMI', '오즈비']} (11주차)", f"{np.exp(m.beta_[allc.index('BMI')]):.3f}"),
]
scripts = sorted(glob.glob("notebooks/*.py") + glob.glob("src/*.py")); bad = []
for s_ in scripts:
    try: py_compile.compile(s_, doraise=True)
    except Exception as e: bad.append(s_)
checks.append(("스크립트 문법 점검", f"{len(scripts)}개", f"{len(scripts) - len(bad)}개 통과"))
t29 = pd.DataFrame(checks, columns=["항목", "기존 결과", "다시 실행한 값"])
t29["일치"] = ["O" if (a.split(" (")[0].replace(",", "") == b.replace(",", "") or (a.split("개")[0] == b.split("개")[0])) else "확인" for a, b in zip(t29["기존 결과"], t29["다시 실행한 값"])]
print(t29.to_string(index=False)); t29.to_csv(out + "table29_repro.csv", index=False, encoding="utf-8-sig")
import importlib.metadata as md
open("requirements.txt", "w").write("\n".join(f"{p}=={md.version(p)}" for p in ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib"]) + "\n")
print("done")
