# 2611_CAR-LoRA_ToyPJT

2026.11, Toy Project to study CAR LoRA Structure

## 프로젝트 소개

CAR-LoRA(Compression-Aware Robust LoRA, ICLR 2026)를 처음 제안한 논문을 공부하고, 논문이 주장하는 **압축 강건성**을 직접 확인해 보기 위한 토이 프로젝트입니다. 범위는 논문에서 다룬 압축 관련 주제(3.2절, 4.2절, 4.4절, 부록 E.1, E.3)로 한정합니다.

- 모델: `Qwen/Qwen2.5-0.5B` · 데이터: CommonsenseQA (검증 세트를 평가에 사용)
- 압축 연산자: INT8, FP4, NF4 (fake-quant), 구조적 프루닝 10%, 레이어 스킵 2개
- 학습 방법(arm): LoRA, 포맷별 QLoRA(INT8/NF4/FP4), CAR-LoRA, CAR-LoRA(NF4 제외), CAR-LoRA(양자화만 / 구조만)
- 평가: 모든 arm × {BF16, INT8, NF4, FP4, INT4, INT3, INT2, SP, LS} 정확도 행렬

| 가설 | 논문 근거 |
| --- | --- |
| H1 일반 LoRA는 압축에 약하다 | 3.2절, 그림 3 |
| H2 CAR-LoRA 하나 ≈ 포맷별 QLoRA | 식 3, 표 1 |
| H3 학습 때 안 본 압축(NF4)에도 일반화 | 표 3 |
| H4 여러 종류 압축을 섞어야 둘 다 강해진다 | 부록 표 5 |
| H5 INT3/INT2 극단 양자화의 한계 | 부록 표 7 |

## 구조

```
configs/full.yaml        전체 실험 (데이터 100%, seed 3개)
configs/preflight.yaml   preflight (데이터 1/10, seed 1개) — full.yaml을 상속
src/carlora/data.py      CSQA 로드, 프롬프트("Answer:" 뒤 A~E 한 글자)
src/carlora/compress.py  압축 연산자 C_j, full-precision backward(STE), SP/LS 훅
src/carlora/engine.py    모델 구성, bi-level 학습 루프, 평가, ε_gen 계산
scripts/run.py           모든 arm 학습 → 평가 행렬 → CSV → 리포트
scripts/report.py        report.md + 히트맵·손실 그래프 생성
configs/sweep.yaml       압축 강도 스윕 설정 (비트 수 / 프루닝 비율 / 스킵 레이어 수)
scripts/sweep.py         저장된 어댑터로 강도 스윕 평가만 수행 (재학습 없음)
scripts/sweep_report.py  sweep_report.md + 강도별 정확도 곡선 생성
scripts/run_preflight.sh RunPod에서 한 번에 preflight 실행
tests/smoke_test.py      인터넷·GPU 없이 도는 작은 모델 동작 점검
```

## 실행 (RunPod A100)

```bash
git clone https://github.com/Blooming-Park/2611_CAR-LoRA_ToyPJT.git && cd 2611_CAR-LoRA_ToyPJT
bash scripts/run_preflight.sh          # 1) smoke test  2) 데이터 1/10 preflight
```

끝나면 `results/preflight/report.md`에 다음이 정리됩니다.

1. 동작 점검표 (양자화 오차, arm별 손실 감소, 연산자 샘플링, 압축이 실제로 결과를 바꾸는지)
2. 정확도 행렬과 히트맵 (`accuracy_heatmap.png`)
3. H1~H5 요약 수치, ε_gen 근사
4. 학습 손실 그래프 (`train_loss.png`)
5. 전체 실행 예상 시간

결과를 공유하려면 `results/preflight/`를 커밋해 푸시하면 됩니다(어댑터 가중치는 `.gitignore`로 제외). preflight가 문제없으면 전체 실험을 돌립니다.

```bash
python scripts/run.py --config configs/full.yaml
```

### 압축 강도 스윕 (평가 전용)

전체 실험이 저장한 어댑터 24개(+ zero-shot)를 다시 불러와, 압축을 점점 세게 걸며 정확도를 잽니다. 재학습이 없어 A100에서 30분 안팎이면 끝납니다.

| 축 | 강도 |
| --- | --- |
| 양자화 비트 수 | BF16 → INT8 → INT6 → INT5 → INT4 → INT3 → INT2 |
| 구조적 프루닝 | MLP 채널 0% → 5% → … → 30% 제거 |
| 레이어 스킵 | 24개 중 0 → 1 → … → 6개 건너뜀 (레이어 조합 3가지 평균) |

```bash
# 전체 실험 결과가 /workspace/full_results 에 있을 때
python scripts/sweep.py --source /workspace/full_results
```

결과는 `results/sweep_full/`에 저장됩니다: `sweep_report.md`, `sweep_main.png`(LoRA·QLoRA·CAR-LoRA 비교), `sweep_ablation.png`(양자화만/구조만 분해), `sweep.csv`.
레이어 스킵 점은 여러 레이어 조합의 평균이라, 전체 실험 표의 LS 값(고정된 조합 1개)과 조금 다를 수 있습니다.

## 구현 메모

- 양자화는 학습·평가 모두 fake-quant(양자화 후 역양자화, 블록 64)로 시뮬레이션합니다. "QLoRA" arm은 같은 방식으로 고정 압축된 베이스 위에서 학습한 특화 어댑터입니다.
- 순전파는 압축 가중치 C(W0), 역전파는 W0를 씁니다(`backward: full_precision`).
- 논문에 없는 값은 고정했습니다: 안쪽 루프 12 스텝(배치 64, 연산자당 약 800문항), 균등 샘플링, 프루닝 10%, 스킵 2개 레이어.
- 임베딩과 lm_head는 압축하지 않습니다.

## 진행 상황

- [x] 저장소 생성
- [x] 논문 정리
- [x] 실험 설계
- [x] preflight 파이프라인 구현 (CPU smoke test 통과)
- [x] RunPod preflight 실행 및 결과 검토
- [x] 전체 실험 (seed 3개, 167.9분)
- [ ] 압축 강도 스윕 (평가 전용)
- [ ] 스터디 발표 자료
