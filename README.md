# Prudential 생명보험 위험등급 예측 — 통계 파트

2026년 2학기 팀 프로젝트의 통계 파트. 순서형 로지스틱 회귀(비례오즈)로 생명보험 가입 신청자의 위험등급(1~8)을 예측하고 변수 그룹별 기여도를 정량화.

## 데이터
- Kaggle Prudential Life Insurance Assessment의 train.csv를 data/ 폴더에 둠 (저장소에는 포함하지 않음)
- 평가는 train을 Response 층화 8:2(random_state=42)로 나눠 진행

## 폴더 구성
- src/preprocess.py : 결측 처리, 문자형 분해, 보험이력 재코딩
- src/ordinal.py : 순서형 로지스틱(비례오즈, 부분 비례오즈) 추정, 등급 경계 조정
- notebooks/weekNN_*.py : 주차별 분석 스크립트 (저장소 최상위에서 실행)
- figures/weekNN/ : 주차별 표(csv)와 그림(png)
- reports/ : EDA·전처리 리포트, 모델링 결과 리포트, 통계 파트 종합 분석보고서

## 실행 순서
- 1~3주차: week01_data_structure.py, week02_eda_missing.py, week03_preprocess.py
- 5주차: week05_model_design.py (변수 선택, 비례오즈 가정 점검)
- 6~7주차: week06_fit_models.py, week07_group_contribution.py (M1~M5, 그룹 기여도)
- 8~9주차: week08_reference_ppo.py, week09_cv_stability.py (기준 수준, 부분 비례오즈, 5-fold)
- 10~11주차: week10_final_eval.py, week11_interpretation.py (최종 성능, 오즈비·신뢰구간)
- 13주차: week13_reproducibility.py (처음부터 다시 실행해 결과 일치 확인)

## 주요 결과
| 항목 | 값 |
|---|---|
| Validation QWK (경계 조정) | 0.604 |
| 5-fold QWK | 0.603 ± 0.008 |
| 그룹 고유 기여 1·2위 | 의료이력 0.070, 신체정보 0.054 |
| BMI 오즈비 (1 표준편차) | 0.461 |

## 환경
- Python 3.10, 패키지 버전은 requirements.txt
