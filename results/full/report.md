# CAR-LoRA 토이 실험 리포트: `full`

- 모델: `Qwen/Qwen2.5-0.5B` · GPU: NVIDIA A100 80GB PCIe · torch 2.8.0+cu129
- 데이터: CSQA 학습 9741문항 (비율 1.0), 평가 1221문항 (비율 1.0), seed [0, 1, 2]
- 총 소요: 167.9분 (학습 160.0분, 평가 5.9분)

## 1. 동작 점검

| 점검 항목 | 결과 | 값 |
| --- | --- | --- |
| 양자화 오차가 비트 수에 따라 커짐 | PASS | INT8 0.007, NF4 0.094, FP4 0.107, INT4 0.116, INT3 0.268, INT2 0.725 |
| carlora: 학습 손실 감소 | PASS | 0.856 → 0.034 |
| carlora_quant_only: 학습 손실 감소 | PASS | 0.451 → 0.002 |
| carlora_struct_only: 학습 손실 감소 | PASS | 0.941 → 0.166 |
| carlora_unseen_nf4: 학습 손실 감소 | PASS | 0.802 → 0.131 |
| lora: 학습 손실 감소 | PASS | 0.842 → 0.036 |
| qlora_fp4: 학습 손실 감소 | PASS | 0.892 → 0.011 |
| qlora_int8: 학습 손실 감소 | PASS | 0.841 → 0.025 |
| qlora_nf4: 학습 손실 감소 | PASS | 0.898 → 0.010 |
| carlora: 모든 압축 연산자가 샘플링됨 | PASS | int8=58, fp4=50, nf4=48, sp=42, ls=57 |
| carlora_unseen_nf4: 모든 압축 연산자가 샘플링됨 | PASS | int8=70, fp4=69, sp=56, ls=60 |
| carlora_quant_only: 모든 압축 연산자가 샘플링됨 | PASS | int8=89, fp4=75, nf4=91 |
| carlora_struct_only: 모든 압축 연산자가 샘플링됨 | PASS | sp=133, ls=122 |
| carlora: 모든 압축 연산자가 샘플링됨 | PASS | int8=57, fp4=43, nf4=49, sp=48, ls=58 |
| carlora_unseen_nf4: 모든 압축 연산자가 샘플링됨 | PASS | int8=63, fp4=66, sp=62, ls=64 |
| carlora_quant_only: 모든 압축 연산자가 샘플링됨 | PASS | int8=81, fp4=83, nf4=91 |
| carlora_struct_only: 모든 압축 연산자가 샘플링됨 | PASS | sp=116, ls=139 |
| carlora: 모든 압축 연산자가 샘플링됨 | PASS | int8=62, fp4=46, nf4=50, sp=49, ls=48 |
| carlora_unseen_nf4: 모든 압축 연산자가 샘플링됨 | PASS | int8=69, fp4=59, sp=59, ls=68 |
| carlora_quant_only: 모든 압축 연산자가 샘플링됨 | PASS | int8=85, fp4=78, nf4=92 |
| carlora_struct_only: 모든 압축 연산자가 샘플링됨 | PASS | sp=121, ls=134 |
| LoRA 학습이 zero-shot보다 나음 (BF16) | PASS | 54.7 → 66.1 |
| 압축을 걸면 평가 손실(NLL)이 실제로 바뀜 | PASS | 변화 없음: 없음 |
| NaN/Inf 없이 완료 | PASS | 24개 학습 실행 |

## 2. 정확도 행렬 (%, seed 평균)

| 학습 \ 평가 | BF16 | INT8 | NF4 | FP4 | INT4 | INT3 | INT2 | SP | LS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero_shot | 54.7 | 54.2 | 49.5 | 49.1 | 43.9 | 19.7 | 21.8 | 21.4 | 25.7 |
| lora | 66.1 ±0.8 | 66.1 ±0.6 | 63.6 ±0.9 | 63.2 ±0.9 | 62.5 ±0.3 | 20.7 ±1.3 | 19.3 ±0.7 | 20.1 ±0.4 | 40.7 ±2.6 |
| qlora_int8 | 66.4 ±0.7 | 66.5 ±0.5 | 64.1 ±0.9 | 63.3 ±0.6 | 62.2 ±0.7 | 21.5 ±0.9 | 20.1 ±1.0 | 20.7 ±0.7 | 43.1 ±2.3 |
| qlora_nf4 | 66.0 ±1.3 | 65.8 ±1.0 | 64.2 ±0.8 | 63.9 ±0.3 | 62.0 ±0.7 | 23.2 ±0.8 | 19.2 ±0.3 | 22.0 ±0.5 | 42.8 ±3.4 |
| qlora_fp4 | 66.5 ±0.6 | 66.8 ±0.8 | 65.1 ±0.2 | 64.6 ±0.6 | 62.2 ±1.1 | 28.5 ±2.0 | 19.2 ±0.5 | 21.3 ±0.2 | 40.8 ±2.5 |
| carlora | 64.6 ±0.5 | 64.6 ±0.6 | 63.7 ±0.5 | 64.0 ±0.5 | 62.7 ±0.5 | 51.4 ±0.4 | 20.0 ±0.2 | 61.0 ±0.3 | 61.4 ±0.7 |
| carlora_unseen_nf4 | 65.4 ±1.4 | 65.3 ±1.5 | 63.6 ±1.3 | 63.7 ±1.2 | 63.1 ±1.9 | 51.1 ±1.4 | 20.4 ±1.8 | 61.5 ±0.8 | 62.9 ±1.9 |
| carlora_quant_only | 65.0 ±0.7 | 64.6 ±0.9 | 62.9 ±0.8 | 63.1 ±1.0 | 61.1 ±0.5 | 39.5 ±2.7 | 19.4 ±0.4 | 27.3 ±2.0 | 51.3 ±3.1 |
| carlora_struct_only | 64.9 ±0.5 | 64.8 ±0.3 | 64.4 ±0.4 | 64.2 ±1.0 | 63.6 ±0.8 | 53.5 ±0.3 | 19.7 ±1.8 | 59.7 ±0.8 | 64.3 ±0.8 |

![accuracy heatmap](accuracy_heatmap.png)

## 3. 가설별 요약

| 가설 | 값 |
| --- | --- |
| H1 일반 LoRA는 압축에 약하다 (R_k) | INT8 1.00, NF4 0.96, FP4 0.96, INT4 0.95, INT3 0.31, INT2 0.29, SP 0.30, LS 0.62 |
| H2 CAR-LoRA − 포맷별 QLoRA | INT8 -2.0%p, NF4 -0.5%p, FP4 -0.6%p |
| H3 미학습 NF4: CAR-LoRA(NF4 제외) − QLoRA[NF4] | -0.5%p |
| H4 분해 실험 (INT4 / LS) | lora 62.5 / 40.7, carlora_quant_only 61.1 / 51.3, carlora_struct_only 63.6 / 64.3, carlora 62.7 / 61.4 |
| H5 극단 양자화 (INT4 → INT3 → INT2) | lora: 62.5 → 20.7 → 19.3 / carlora: 62.7 → 51.4 → 20.0 |

정리 1의 ε_gen 근사 (‖ΔW_CAR − ΔW_QLoRA,k‖_F): FP4 29.686, INT8 29.618, NF4 29.615

## 4. 학습 손실

![train loss](train_loss.png)
