# CAR-LoRA 토이 실험 리포트: `preflight`

- 모델: `Qwen/Qwen2.5-0.5B` · GPU: NVIDIA A100 80GB PCIe · torch 2.8.0+cu129
- 데이터: CSQA 학습 975문항 (비율 0.1), 평가 123문항 (비율 0.1), seed [0]
- 총 소요: 6.5분 (학습 5.4분, 평가 0.3분)

전체 실행(full.yaml) 예상: 학습 약 2.7시간 + 평가 약 0.2시간 = **약 2.9시간** (이번 실행 시간을 데이터 비율과 seed 수로 단순 환산).

## 1. 동작 점검

| 점검 항목 | 결과 | 값 |
| --- | --- | --- |
| 양자화 오차가 비트 수에 따라 커짐 | PASS | INT8 0.007, NF4 0.094, FP4 0.107, INT4 0.116, INT3 0.268, INT2 0.725 |
| carlora: 학습 손실 감소 | PASS | 3.255 → 2.137 |
| carlora_quant_only: 학습 손실 감소 | PASS | 1.214 → 0.000 |
| carlora_struct_only: 학습 손실 감소 | PASS | 2.485 → 0.423 |
| carlora_unseen_nf4: 학습 손실 감소 | PASS | 2.624 → 0.116 |
| lora: 학습 손실 감소 | PASS | 1.132 → 0.001 |
| qlora_fp4: 학습 손실 감소 | PASS | 1.402 → 0.001 |
| qlora_int8: 학습 손실 감소 | PASS | 1.126 → 0.001 |
| qlora_nf4: 학습 손실 감소 | PASS | 1.353 → 0.002 |
| carlora: 모든 압축 연산자가 샘플링됨 | PASS | int8=4, fp4=2, nf4=6, sp=6, ls=9 |
| carlora_unseen_nf4: 모든 압축 연산자가 샘플링됨 | PASS | int8=7, fp4=5, sp=7, ls=8 |
| carlora_quant_only: 모든 압축 연산자가 샘플링됨 | PASS | int8=8, fp4=11, nf4=8 |
| carlora_struct_only: 모든 압축 연산자가 샘플링됨 | PASS | sp=10, ls=17 |
| LoRA 학습이 zero-shot보다 나음 (BF16) | PASS | 38.2 → 52.0 |
| 압축을 걸면 평가 손실(NLL)이 실제로 바뀜 | PASS | 변화 없음: 없음 |
| NaN/Inf 없이 완료 | PASS | 8개 학습 실행 |

## 2. 정확도 행렬 (%, seed 평균)

| 학습 \ 평가 | BF16 | INT8 | NF4 | FP4 | INT4 | INT3 | INT2 | SP | LS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero_shot | 38.2 | 36.6 | 42.3 | 36.6 | 35.0 | 26.0 | 19.5 | 22.8 | 22.8 |
| lora | 52.0 | 51.2 | 50.4 | 44.7 | 48.0 | 19.5 | 23.6 | 21.1 | 32.5 |
| qlora_int8 | 52.0 | 51.2 | 50.4 | 48.0 | 46.3 | 20.3 | 22.0 | 16.3 | 33.3 |
| qlora_nf4 | 51.2 | 52.0 | 45.5 | 42.3 | 45.5 | 20.3 | 26.8 | 18.7 | 32.5 |
| qlora_fp4 | 54.5 | 53.7 | 54.5 | 47.2 | 43.1 | 19.5 | 19.5 | 22.8 | 35.0 |
| carlora | 49.6 | 50.4 | 46.3 | 50.4 | 48.8 | 24.4 | 21.1 | 43.9 | 39.8 |
| carlora_unseen_nf4 | 48.0 | 48.0 | 48.8 | 39.8 | 48.8 | 26.8 | 13.8 | 43.1 | 43.1 |
| carlora_quant_only | 51.2 | 51.2 | 48.0 | 46.3 | 48.8 | 21.1 | 24.4 | 15.4 | 33.3 |
| carlora_struct_only | 49.6 | 49.6 | 48.0 | 44.7 | 48.8 | 33.3 | 19.5 | 40.7 | 45.5 |

![accuracy heatmap](accuracy_heatmap.png)

## 3. 가설별 요약

| 가설 | 값 |
| --- | --- |
| H1 일반 LoRA는 압축에 약하다 (R_k) | INT8 0.98, NF4 0.97, FP4 0.86, INT4 0.92, INT3 0.38, INT2 0.45, SP 0.41, LS 0.63 |
| H2 CAR-LoRA − 포맷별 QLoRA | INT8 -0.8%p, NF4 +0.8%p, FP4 +3.3%p |
| H3 미학습 NF4: CAR-LoRA(NF4 제외) − QLoRA[NF4] | +3.3%p |
| H4 분해 실험 (INT4 / LS) | lora 48.0 / 32.5, carlora_quant_only 48.8 / 33.3, carlora_struct_only 48.8 / 45.5, carlora 48.8 / 39.8 |
| H5 극단 양자화 (INT4 → INT3 → INT2) | lora: 48.0 → 19.5 → 23.6 / carlora: 48.8 → 24.4 → 21.1 |

정리 1의 ε_gen 근사 (‖ΔW_CAR − ΔW_QLoRA,k‖_F): FP4 8.122, INT8 7.942, NF4 7.953

## 4. 학습 손실

![train loss](train_loss.png)

> 평가 문항이 123개라 1문항이 0.8%p입니다. preflight 수치는 코드 동작 확인용이며 가설 판단은 full 실행으로 합니다.
