"""통계모델(순서형 로지스틱 회귀)용 전처리 파이프라인."""
import numpy as np, pandas as pd

DROP_HIGH_MISSING = ["Medical_History_10", "Medical_History_32", "Medical_History_24"]  # 결측 90% 이상
CONT_WITH_MISSING = ["Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
                     "Insurance_History_5", "Family_Hist_2", "Family_Hist_3",
                     "Family_Hist_4", "Family_Hist_5", "Medical_History_1", "Medical_History_15"]

def preprocess(df, medians=None):
    """결측지시변수 + train 중앙값 대치, 고결측 제거, Product_Info_2 분해·원핫."""
    X = df.drop(columns=["Id", "Response"], errors="ignore").copy()
    X = X.drop(columns=DROP_HIGH_MISSING)
    fit = medians is None
    if fit:
        medians = {c: X[c].median() for c in CONT_WITH_MISSING}
    for c in CONT_WITH_MISSING:
        X[c + "_na"] = X[c].isna().astype(int)
        X[c] = X[c].fillna(medians[c])
    # Family_Hist_2/3, 4/5는 거의 배타적으로 기록됨 → 지시변수가 사실상 서로 보완
    X["PI2_letter"] = X["Product_Info_2"].str[0]
    X["PI2_num"] = X["Product_Info_2"].str[1].astype(int)
    X = pd.get_dummies(X.drop(columns=["Product_Info_2"]), columns=["PI2_letter"], drop_first=True, dtype=int)
    return X, medians


def recode_insurance_history(X):
    """5주차 설계 결정: 보험이력 범주 코드를 숫자 그대로 쓰지 않고 재코딩.
    Insurance_History_3·4·7·8·9의 특정 코드와 _5 결측이 같은 약 2.5만 명(42.7%)에서 99.85% 동시에 나타남
    → '보험이력 없음' 지시변수(IH_none) 하나로 통합하고, 나머지는 수준별 더미로 바꾼다.
    이력 있는 사람 안에서 IH_1=2와 IH_8=3은 98.2% 일치(r=0.964) → IH_8은 제외."""
    X = X.copy()
    X["IH_none"] = X["Insurance_History_5_na"]
    X["IH1_2"] = ((X["Insurance_History_1"] == 2) & (X["IH_none"] == 0)).astype(int)
    X["IH2_3"] = (X["Insurance_History_2"] == 3).astype(int)
    X["IH4_2"] = (X["Insurance_History_4"] == 2).astype(int)
    X["IH7_2"] = (X["Insurance_History_7"] == 2).astype(int)
    X["IH9_1"] = (X["Insurance_History_9"] == 1).astype(int)
    drop = ["Insurance_History_%d" % i for i in (1, 2, 3, 4, 7, 8, 9)] + ["Insurance_History_5_na"]
    return X.drop(columns=drop)
