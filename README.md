# 인공지능 융합 프로젝트: 순위 신경망으로 특수교육 자료 검색 정확도 높이기

장애 학생 한 명 한 명에게 맞는 자료를 더 정확히 찾아 주는 일로 SDG 4.5(양질의 교육)와 SDG 10.2(불평등 감소)에 보탬이 되려는 프로젝트입니다.

**학생에게 맞는 교육과정·수업 사례 문서를 더 위로 올리는 순위 인공신경망**

특수교사용 AI 플랫폼 '같이학습'은 학생 프로필로 교육과정 문서와 수업 사례를 검색(RAG)한 뒤 그 근거로 교안을 만듭니다.
검색이 엉뚱한 수준의 자료를 위에 올리면 교안 전체가 틀어집니다. 해커톤 때는 사람이 정한 규칙 점수(가중치 72가지 중 선택)로 순위를 고쳤는데,
이 저장소는 그 규칙 대신 **인공신경망이 판단 기록으로 순위 매기는 법을 배우게** 하고, 기존 방식과 같은 조건에서 비교합니다.

- **SDG 4.5 (양질의 교육, 장애 학생의 교육 접근)**: 학생 수준·제시 방식에 맞는 자료를 더 정확히 찾아 줌
- **SDG 10.2 (불평등 감소)**: 교사 1명이 4명 이상을 맡는 현실에서, 선생님 기록이 쌓일수록 나아지는 검색 구조를 실험으로 확인

> 🔗 **시연 페이지**: https://dawnstar09.github.io/gachi-rag-ann/
> (`index.html` 하나라 내려받아 더블클릭해도 열립니다. ANN 점수는 브라우저에서 직접 계산합니다.)

![시연 화면](figures/fig10_web_demo.png)

---

## 1. 결과 한눈에 (시험용 학생 30명, nDCG@10)

| 방식 | 수업 사례 검색 | 교육과정 검색 | 전체 |
|---|---|---|---|
| D 기존 검색 (LSA + BM25 → RRF) | 0.617 | 0.596 | 0.606 |
| F 규칙 보정 (서비스, 가중치 72가지 격자) | 0.838 | 0.799 | 0.819 |
| 선형 회귀 (Ridge) | 0.855 | 0.793 | 0.824 |
| 랜덤 포레스트 | 0.912 | 0.851 | 0.882 |
| **ANN 순위 신경망 (RankNet, 시드 5개 평균)** | **0.900** | **0.848** | **0.874** |

- ANN − F = **+0.055** (부트스트랩 95% 신뢰구간 [0.035, 0.077], 60개 중 44승 9무 7패, 윌콕슨 p ≈ 1×10⁻⁶)
- 랜덤 포레스트는 ANN과 비슷하거나 조금 높음(−0.008, 신뢰구간 [−0.025, +0.013]). 서비스에는 가볍고(가중치 3,969개, 42KB) 기록이 쌓이면 이어서 학습할 수 있는 ANN을 씀
- 선생님 기록이 **5명분**만 있어도 10번 중 9번 ANN이 규칙을 앞섬(그림 8), 학습 정답의 40%를 흔들어도 규칙보다 높음(그림 9)

![모델 비교](figures/fig5_model_comparison.png)

## 2. 어떻게 만들었나

| 단계 | 스크립트 | 결과물 |
|---|---|---|
| 1. 수집: 같이학습 검색 코드를 그대로 돌려 학생 60명 × 문서 묶음 2개 × 후보 40개 기록 | `01_collect_features.py` | `data/raw_rerank_logs.csv` (4,800행) |
| 2. 전처리·시각화: 결측 분리, log 변환, 학생별 0~1 정규화, 원-핫 | `02_preprocess_and_viz.py` | **`iep_rag_preprocessed.csv`** (특징 28개), 그림 1~4 |
| 3. 최적 조건 탐색: 생성형 AI가 제안한 후보 40개를 학생 단위 5겹 교차검증 | `03_search_conditions.py` | `results/cv_*.csv`, 그림 6 |
| 4. 최종 학습·시험: 시험용 30명에서 딱 한 번 비교, 신뢰구간·검정, 특징 빼 보기, 중요도 | `04_train_eval.py` | `results/test_results.json`, `results/ann_model.json`, 그림 5·7 |
| 5. 선생님 기록 양·판단 흔들림 실험 | `05_learning_curve.py` | `results/learning_curve*.csv/json`, 그림 8·9 |
| 6. 시연 페이지 | `06_build_demo.py` | `index.html` |

- 순위 신경망은 numpy로 직접 구현했습니다(`rank_ann.py`): 입력 28 → 64 → 32 → 점수 1, ReLU, Adam, L2, 손실 3종(MSE · RankNet · LambdaRank).
- 역전파가 맞는지 수치 미분과 비교하는 기울기 검사: `tests/test_rank_ann.py`
- 생성형 AI 프롬프트 원문과 받은 답: `prompts/README.md`

## 3. 실행 방법

```bash
pip install -r requirements.txt
python 01_collect_features.py      # 2초
python 02_preprocess_and_viz.py    # 5초
python 03_search_conditions.py prompts/candidates_v1.json          # 약 4분
python 03_search_conditions.py prompts/candidates_v2_round1.json   # 약 2분
python 03_search_conditions.py prompts/candidates_v2_round2.json   # 약 2분
python 04_train_eval.py            # 30초
python 05_learning_curve.py --rerun   # 약 6분
python 06_build_demo.py
python -m pytest -q tests          # 7개 통과
```

난수 시드를 모두 고정했습니다. 저장소에 들어 있는 수집 기록(`data/raw_rerank_logs.csv`)으로 2단계부터 돌리면 같은 숫자가 나옵니다.
1단계부터 새로 수집하면 행렬 곱의 실수 오차(최대 2.6×10⁻⁷) 때문에 숫자가 조금 달라질 수 있습니다.
CPU 2코어 리눅스에서 처음부터 다시 돌려 본 결과 최종 ANN 0.8738 → 0.8739, 결론은 같았습니다.

## 4. 파일 구조

```
gachi_rag/            같이학습 서버의 검색 코드(backend/app/rag) 사본: LSA·BM25·RRF·규칙 보정
data/                 검색 문서(총론 80·지도 요령 32·사례 160), 평가 학생·정답, 수집 기록
  eval/               가상 학생 60명(queries.jsonl), 정답 등급 1,648개(qrels.jsonl)
  build_scripts/      위 데이터를 만든 코드(출처 확인용)
iep_rag_preprocessed.csv   제출용 전처리 데이터
common.py             nDCG, 규칙 보정 재현·조정, 학생 단위 교차검증
rank_ann.py           순위 신경망 (numpy)
prompts/              생성형 AI 프롬프트와 후보 목록
results/              교차검증·시험 결과, 학습된 모델
figures/              그림 1~10
web/template.html     시연 페이지 틀 → index.html
```

## 5. 데이터 출처와 한계

| 자료 | 출처 | 실제/합성 |
|---|---|---|
| 특수교육 교육과정 총론 80조각 | 교육부 고시 제2022-34호 [별책 1] | 실제 |
| 지도 요령 32개 | 2022 개정 특수교육 기본 교육과정 수학을 팀이 정리 | 실제(요약) |
| 수업 사례 160개 | 시험용으로 만든 가상 사례 (`synthetic=true`) | **합성** |
| 학생 60명, 정답 등급 | 문서 개념·학교급·접근 특성 기준으로 매김 | **합성** |

- 정답이 문서 정보(개념·학교급·접근 특성)로 만들어져서, 같은 정보를 쓰는 규칙 보정과 ANN 모두 실제보다 점수가 높게 나왔을 수 있습니다. 숫자는 **같은 조건에서 방식끼리 비교한 값**으로 봐 주세요.
- 규칙 정보를 빼고 검색 신호만 줘도 ANN이 기존 검색보다 0.054 높았습니다(정답 규칙과 직접 겹치지 않는 부분).
- 실제 성능은 특수교사가 후보마다 0~3점을 매긴 정답으로 다시 재야 합니다. 해커톤 저장소의 `make_pool.py` 양식으로 받을 계획입니다.

## 6. 방법의 원 논문

- RankNet: Burges 외 (2005), *Learning to Rank using Gradient Descent*, ICML
- LambdaRank: Burges (2010), *From RankNet to LambdaRank to LambdaMART: An Overview*, Microsoft Research
- Adam: Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*, ICLR
- nDCG: Järvelin & Kekäläinen (2002), *Cumulated Gain-based Evaluation of IR Techniques*
- RRF: Cormack 외 (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*
- LSA: Deerwester 외 (1990), *Indexing by Latent Semantic Analysis* · BM25: Robertson & Zaragoza (2009)
- LETOR(질의별 정규화): Qin 외 (2010), *LETOR: A benchmark collection for research on learning to rank for information retrieval*
