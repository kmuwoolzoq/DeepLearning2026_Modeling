# DeepLearning2026 — Financial sLLM Modeling

## 1. Project Overview

본 프로젝트는 **Qwen3-4B 기반 금융 도메인 특화 소형 언어모델(sLLM)**을 구축하고, Fine-tuning 전후의 금융 전문 지식 및 추론 능력을 비교·분석하는 것을 목적으로 한다.

보험, 은행, 증권 분야의 금융 상담 QA 데이터를 활용하여 Supervised Fine-tuning(SFT)을 수행하였으며, 제한된 연산 자원에서 효율적인 학습을 진행하기 위해 LoRA(Low-Rank Adaptation)를 적용하였다.

본 Repository는 모델 학습, 하이퍼파라미터 탐색, 최종 모델 선정 및 성능 평가 과정을 포함한다.

데이터 탐색 및 전처리 과정은 아래 Repository에서 확인할 수 있다.

- **EDA Repository:** [DeepLearning2026_EDA](https://github.com/kmuwoolzoq/DeepLearning2026_EDA)
- **Base Model:** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

---

## 2. Research Objectives

- 금융 상담 데이터 학습을 통한 금융 도메인 적응
- LoRA 기반 Parameter-Efficient Fine-tuning
- Learning Rate 탐색을 통한 학습 성능 최적화
- Base Model과 Fine-tuned Model의 금융 전문 지식 및 추론 능력 비교
- 금융 전문가 블라인드 평가를 통한 실제 상담 답변 품질 검증
- 재현 가능한 모델 학습 및 평가 파이프라인 구축

---

## 3. Project Pipeline

본 프로젝트는 전체 학습에 앞서 소규모 실험을 진행하고, 실험 결과를 바탕으로 점진적으로 학습 규모를 확대하는 방식으로 설계하였다.

```mermaid
flowchart TD
    A[Financial QA Dataset] --> B[EDA and Preprocessing]
    B --> C[Train Dataset: 79,996]
    B --> D[Validation Dataset: 9,895]
    B --> E[Qualitative Test Dataset: 105]
    C --> F[Base Model Inference Debug]
    F --> G[Debug Training: 5K]
    G --> H[Learning Rate Search: 20K]
    D --> H
    H --> I[Best Learning Rate: 2e-4]
    I --> J[Final Fine-tuning: 79,996]
    D --> J
    J --> K[Best Checkpoint Selection]
    K --> L[Quantitative Evaluation]
    K --> M[Qualitative Evaluation]
    E --> M
    L --> N[Base vs Fine-tuned Comparison]
    M --> N
```

---

## 4. Dataset

AI Hub 금융 상담 QA 데이터를 활용하였으며, 보험, 은행, 증권의 세 가지 금융 분야로 구성하였다.

### 4.1 Dataset Distribution

| Domain | Training | Validation | Qualitative Test |
|---|---:|---:|---:|
| Banking | 39,996 | 4,965 | 35 |
| Insurance | 24,000 | 2,965 | 35 |
| Securities | 16,000 | 1,965 | 35 |
| **Total** | **79,996** | **9,895** | **105** |

### 4.2 Dataset Design

- 금융 상담 질문 및 답변을 Qwen Chat Template에 적합한 Messages 형식으로 변환
- 결측 데이터 및 Split 내부 중복 데이터 제거
- Training과 Validation 간 중복 검사
- 금융 분야별 균형 및 상담 주제의 다양성을 고려한 정성평가 데이터 추출
- 정성평가 데이터 105개를 모델 학습 및 하이퍼파라미터 선택 과정에서 제외
- Gold Dataset과 Blind Dataset을 분리하여 평가 과정에서 기준 답변 노출 방지

상세한 데이터 전처리 및 샘플링 방법은 EDA Repository에서 확인할 수 있다.

---

## 5. Model Architecture & Training Method

### 5.1 Base Model

| Item | Configuration |
|---|---|
| Model | Qwen/Qwen3-4B |
| Architecture | Decoder-only Transformer |
| Total Parameters | 4,055,498,240 |
| Trainable Parameters | 33,030,144 |
| Trainable Ratio | 0.8145% |
| Fine-tuning Method | LoRA |
| Training Method | Supervised Fine-tuning (SFT) |
| Framework | PyTorch, Transformers, PEFT, TRL |

### 5.2 LoRA Configuration

전체 모델 파라미터를 업데이트하는 Full Fine-tuning 대신 LoRA를 적용하여 기존 모델의 가중치를 유지하고 저차원 Adapter를 학습하였다.

| Hyperparameter | Value |
|---|---:|
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Bias | none |
| Task Type | CAUSAL_LM |

**Target Modules**

```python
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
```

Attention Layer와 MLP Layer에 LoRA를 적용하여 금융 도메인에 대한 모델의 표현 능력을 조정하였다.

### 5.3 Supervised Fine-tuning

TRL의 SFTTrainer를 활용하여 금융 상담 질문에 대한 기준 답변을 학습하였다.

`completion_only_loss=True`를 적용하여 사용자 질문이 아닌 Assistant 응답 부분을 중심으로 Loss를 계산하도록 구성하였다.

또한 Gradient Accumulation 및 Gradient Checkpointing을 활용하여 GPU 메모리 사용량을 관리하였다.

---

## 6. Experimental Process

### Phase 1. Inference Debug

**Notebook:** [00_inference_debug_final.ipynb](notebook/00_inference_debug_final.ipynb)

본격적인 모델 학습에 앞서 Base Model의 정상적인 추론 여부를 확인하였다.

- GPU 및 CUDA 환경 검증
- Qwen3-4B 모델 및 Tokenizer 로딩
- Chat Template 적용
- 한국어 금융 상담 답변 생성
- Thinking Mode 및 추론 설정 검증

### Phase 2. Debug Training

**Notebook:** [01_debug_training_final.ipynb](notebook/01_debug_training_final.ipynb)

전체 데이터 학습 이전에 소규모 데이터셋을 활용하여 학습 파이프라인의 안정성을 검증하였다.

| Configuration | Value |
|---|---:|
| Training Samples | 5,000 |
| Validation Samples | 1,000 |
| Learning Rate | 1e-4 |
| Epoch | 1 |
| Effective Batch Size | 16 |
| Max Sequence Length | 640 |

**Results**

| Metric | Before Training | After Training |
|---|---:|---:|
| Validation Loss | 2.214828 | 1.174587 |
| Validation Token Accuracy | 60.09% | 69.52% |

Validation Loss가 약 **46.97% 감소**하였으며, 이를 통해 데이터 전처리 및 LoRA 학습 파이프라인이 정상적으로 작동함을 확인하였다.

### Phase 3. Learning Rate Search

**Notebook:** [02_lr_search_revised.ipynb](notebook/02_lr_search_revised.ipynb)

최종 학습에 적합한 Learning Rate를 선정하기 위해 동일한 Training 및 Validation Subset에서 세 가지 학습률을 비교하였다.

- Training Subset: 20,000
- Validation Subset: 2,000
- Epoch: 1
- Seed: 42
- 각 실험은 동일한 Base Model에서 시작
- 선정 기준: Minimum Validation Loss

**Results**

| Learning Rate | Training Loss | Validation Loss |
|---|---:|---:|
| 5e-5 | 1.156482 | 1.102410 |
| 1e-4 | 1.122722 | 1.072292 |
| **2e-4** | **1.094729** | **1.042137** |

실험 결과, 2e-4가 가장 낮은 Validation Loss를 기록하였다.

이에 따라 최종 모델 학습의 Learning Rate를 **2e-4**로 선정하였다.

상세 실험 결과: [LR Search Results](outputs/lr_search/lr_search_results.csv)

### Phase 4. Final Training

**Notebook:** [03_final_training.ipynb](notebook/03_final_training.ipynb)

Debug Training 및 Learning Rate Search 결과를 기반으로 전체 금융 상담 데이터를 학습하였다.

| Hyperparameter | Value |
|---|---:|
| Training Samples | 79,996 |
| Validation Samples | 9,895 |
| Learning Rate | 2e-4 |
| Epoch | 1 |
| Per-device Batch Size | 1 |
| Gradient Accumulation Steps | 16 |
| Effective Batch Size (Single GPU) | 16 |
| Max Sequence Length | 640 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.03 |
| Gradient Checkpointing | True |
| Evaluation Steps | 1,000 |
| Seed | 42 |
| Best Model Selection | Minimum Validation Loss |

---

## 7. Training Results

### 7.1 Final Training Performance

| Metric | Result |
|---|---:|
| Initial Validation Loss | 2.235552 |
| Final Validation Loss | 0.949356 |
| Validation Loss Reduction | **57.53%** |
| Average Training Loss | 0.9893 |
| Final Validation Token Accuracy | 73.69% |
| Total Optimizer Steps | 5,000 |
| Training Runtime | Approximately 10h 45m |
| Best Checkpoint | checkpoint-5000 |

### 7.2 Validation Loss Curve

```mermaid
xychart-beta
    title "Final Training - Validation Loss"
    x-axis "Optimizer Step" [0, 1000, 2000, 3000, 4000, 5000]
    y-axis "Validation Loss" 0 --> 2.5
    line [2.235552, 1.070731, 1.017173, 0.985424, 0.961880, 0.949356]
```

| Optimizer Step | Validation Loss |
|---:|---:|
| 0 | 2.235552 |
| 1,000 | 1.070731 |
| 2,000 | 1.017173 |
| 3,000 | 0.985424 |
| 4,000 | 0.961880 |
| **5,000** | **0.949356** |

학습이 진행됨에 따라 Validation Loss가 지속적으로 감소하였으며, 관측된 학습 구간에서는 뚜렷한 과적합 징후가 나타나지 않았다.

최종적으로 가장 낮은 Validation Loss를 기록한 `checkpoint-5000`을 Best Checkpoint로 선정하였다.

### 7.3 Experimental Summary

| Experiment | Training Size | Learning Rate | Validation Loss |
|---|---:|---:|---:|
| Debug Training | 5,000 | 1e-4 | 1.174587 |
| LR Search | 20,000 | 5e-5 | 1.102410 |
| LR Search | 20,000 | 1e-4 | 1.072292 |
| LR Search | 20,000 | 2e-4 | 1.042137 |
| **Final Training** | **79,996** | **2e-4** | **0.949356** |

실험 단계별 Validation Dataset의 규모와 구성이 다르므로, 위 결과는 학습 진행 과정에 대한 참고 비교이며 학습 데이터 규모 증가에 따른 순수한 인과 효과를 의미하지 않는다.

**Training Logs**

- [Final Training Summary](outputs/final/qwen3_4b_lora/final_training_summary.json)
- [Final Training Log History](outputs/final/qwen3_4b_lora/final_training_log_history.json)
- [Learning Rate Search Results](outputs/lr_search/lr_search_results.csv)
- [Best Learning Rate](outputs/lr_search/best_lr.json)

---

## 8. Model Evaluation

**Notebook:** [04_final_evaluation_final.ipynb](notebook/04_final_evaluation_final.ipynb)

최종 모델의 성능을 검증하기 위해 Base Qwen3-4B와 Fine-tuned Qwen3-4B를 동일한 추론 조건에서 비교하였다.

### 8.1 Evaluation Configuration

| Configuration | Value |
|---|---|
| Thinking Mode | Disabled |
| Sampling | Disabled |
| RAG | Not Applied |
| Seed | 42 |
| Comparison | Base vs Fine-tuned |

RAG를 적용하지 않은 상태에서 모델 자체의 금융 전문 지식 및 응답 능력을 비교함으로써 Fine-tuning의 효과를 분석하였다.

### 8.2 Evaluation Dataset

| Evaluation Type | Samples | Method |
|---|---:|---|
| Quantitative — MCQ | 96 | Accuracy |
| Quantitative — Constructed Response | 34 | Expert / Reasoning Evaluation |
| Qualitative | 105 | Blind A/B Evaluation |
| **Total** | **235** | |

정량평가는 CFA Level III, 투자자산운용사, 손해사정사, 자산관리사 문항을 기반으로 구성하였다.

정성평가는 보험, 은행, 증권 분야별 35개 문항으로 구성하였다.

---

## 9. Quantitative Evaluation Results

### 9.1 Overall MCQ Accuracy

| Model | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Base Qwen3-4B | 53 | 96 | 55.21% |
| **Fine-tuned Qwen3-4B** | **55** | **96** | **57.29%** |

- Absolute Improvement: **+2.08%p**
- Relative Improvement: **+3.77%**

```mermaid
xychart-beta
    title "Base vs Fine-tuned MCQ Accuracy"
    x-axis ["Base", "Fine-tuned"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [55.21, 57.29]
```

### 9.2 Performance by Financial Domain

| Evaluation Source | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| CFA Level III | 55.77% | 61.54% | +5.77%p |
| Insurance (손해사정사) | 70.00% | 80.00% | +10.00%p |
| Investment Management (투자자산운용사) | 42.86% | 28.57% | -14.29%p |
| Financial Planner (자산관리사) | 33.33% | 33.33% | 0.00%p |
| **Overall** | **55.21%** | **57.29%** | **+2.08%p** |

보험 및 CFA Level III 문항에서는 성능 향상이 관측되었으나, 투자자산운용사 문항에서는 성능이 감소하였다.

이는 금융 도메인 Fine-tuning의 효과가 모든 금융 전문 과업에서 동일하게 나타나는 것은 아님을 보여준다.

### 9.3 Prediction Transition Analysis

| Base Model | Fine-tuned Model | Count |
|---|---|---:|
| Correct | Correct | 46 |
| Incorrect | Correct | 9 |
| Correct | Incorrect | 7 |
| Incorrect | Incorrect | 34 |

Fine-tuning 이후 기존 오답 중 9문항이 정답으로 전환되었으나, 기존 정답 중 7문항은 오답으로 전환되었다.

따라서 전체 Accuracy의 변화뿐만 아니라 문항별 정오답 변화에 대한 분석이 필요하다.

현재 평가 규모에서는 관측된 정확도 향상을 통계적으로 유의미한 개선으로 단정하기 어렵다.

**Evaluation Results**

- [Evaluation Summary](outputs/evaluation/evaluation_summary.json)
- [Quantitative Results](outputs/evaluation/quantitative_results.csv)
- [Base Model Predictions](outputs/evaluation/base_quantitative_predictions.jsonl)
- [Fine-tuned Model Predictions](outputs/evaluation/finetuned_quantitative_predictions.jsonl)

---

## 10. Qualitative & Reasoning Evaluation

### 10.1 Constructed Response Evaluation

CFA Level III 서술형 34문항을 대상으로 금융 전문 지식, 계산 과정 및 논리적 추론 능력을 평가하기 위한 채점용 데이터를 구축하였다.

평가 자료에는 질문, 기준 답변, 평가 기준 및 두 모델의 생성 답변이 포함된다.

- [Constructed Response Judge Input](outputs/evaluation/constructed_response_judge_input.jsonl)

### 10.2 Qualitative Evaluation

금융 상담 답변의 실제 품질을 비교하기 위해 독립적으로 분리된 105개 금융 상담 문항을 활용하였다.

평가자 편향을 최소화하기 위해 Base Model과 Fine-tuned Model의 답변을 A/B 형태로 무작위 배치하고, 실제 모델 정보는 별도의 Key 파일로 관리하였다.

주요 평가 관점은 다음과 같다.

- 금융 전문 지식의 정확성
- 질문에 대한 답변 적합성
- 논리적 일관성
- 답변의 충분성
- 금융 상담 답변으로서의 적절성

### 10.3 Evaluation Status

| Evaluation | Status |
|---|---|
| MCQ Prediction & Scoring | Completed |
| Constructed Response Generation | Completed |
| Qualitative Response Generation | Completed |
| Blind A/B Dataset Construction | Completed |
| Constructed Response Expert Scoring | Results Not Yet Included |
| Qualitative Expert Scoring | Results Not Yet Included |

현재 Repository에는 모델별 답변 생성 결과와 전문가 평가용 데이터가 포함되어 있으며, 서술형 및 정성평가의 최종 전문가 채점 결과는 별도로 검증할 예정이다.

---

## 11. Discussion

본 프로젝트에서는 Fine-tuning 이후 Validation Loss가 약 57.53% 감소하였으나, 금융 전문 자격시험의 객관식 정확도는 2.08%p 향상되었다.

이러한 결과는 금융 도메인 적응과 금융 전문 추론 능력이 서로 다른 평가 대상임을 보여준다.

금융 상담 QA 데이터는 금융 용어, 금융 상품 및 제도에 대한 설명 중심으로 구성되어 있다. 특히 전체 학습 데이터 중 약 85%가 핵심 금융 용어 유형에 해당한다.

반면 금융 전문 자격시험은 금융 지식의 응용, 수치 계산, 투자 전략 분석 및 다단계 추론 능력을 요구한다.

따라서 학습 데이터와 평가 데이터 간 과업 차이가 전문 금융시험에서의 제한적인 성능 개선에 영향을 주었을 가능성이 있다.

### Key Findings

- LoRA를 활용하여 전체 파라미터의 약 0.81%만 학습
- 단계적인 실험을 통한 학습 파이프라인 안정성 검증
- Learning Rate Search를 통한 최종 학습률 선정
- 금융 상담 Validation Loss의 지속적인 감소
- 금융 전문 객관식 평가에서 소폭의 성능 향상
- 금융 분야별 상이한 Fine-tuning 효과 확인
- 금융 Reasoning 중심 학습 데이터의 추가 구축 필요성 도출

---

## 12. Limitations & Future Work

### Limitations

- 금융 용어 설명 중심의 학습 데이터 구성
- 금융 계산 및 다단계 추론 데이터 부족 가능성
- 제한적인 Learning Rate 탐색 범위
- 단일 Epoch 및 단일 Seed 기반 학습
- 금융 분야별 평가 문항 수 불균형
- Thinking Mode 활성화 조건에 대한 추가 검증 필요
- 서술형 및 전문가 정성평가 결과 미포함
- 기존 범용 지식 유지 여부에 대한 별도 평가 부족

### Future Work

- 금융 전문가 정성평가 및 서술형 평가 완료
- Fine-tuning 전후 정오답 변화 원인 분석
- 금융 계산 및 Reasoning Dataset 추가 구축
- Epoch, Learning Rate, LoRA Rank에 대한 추가 실험
- 금융 분야별 학습 데이터 구성 최적화
- Thinking Mode 활성화 여부에 따른 성능 비교
- RAG 결합을 통한 금융 전문 지식 및 최신 정보 활용
- 금융 특화 sLLM의 실제 서비스 적용 가능성 검증

---

## 13. Repository Structure

```text
DeepLearning2026_Modeling/
│
├── notebook/
│   ├── 00_inference_debug_final.ipynb
│   ├── 01_debug_training_final.ipynb
│   ├── 02_lr_search_revised.ipynb
│   ├── 03_final_training.ipynb
│   └── 04_final_evaluation_final.ipynb
│
├── outputs/
│   ├── debug/
│   │   ├── 00_base_inference_debug.jsonl
│   │   └── qwen3_4b_lora_5k/
│   │
│   ├── lr_search/
│   │   ├── best_lr.json
│   │   ├── lr_search_results.csv
│   │   ├── lr_search_results.json
│   │   ├── lr_5em05/
│   │   ├── lr_1em04/
│   │   └── lr_2em04/
│   │
│   ├── final/
│   │   └── qwen3_4b_lora/
│   │       ├── final_adapter/
│   │       ├── final_training_summary.json
│   │       └── final_training_log_history.json
│   │
│   └── evaluation/
│       ├── evaluation_summary.json
│       ├── quantitative_results.csv
│       ├── base_quantitative_predictions.jsonl
│       ├── finetuned_quantitative_predictions.jsonl
│       ├── base_qualitative_predictions.jsonl
│       ├── finetuned_qualitative_predictions.jsonl
│       ├── constructed_response_judge_input.jsonl
│       ├── qualitative_expert_ab.jsonl
│       ├── qualitative_expert_ab_key.jsonl
│       └── qualitative_expert_reference.jsonl
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 14. Installation & Reproducibility

### 14.1 Clone Repository

```bash
git clone https://github.com/kmuwoolzoq/DeepLearning2026_Modeling.git
cd DeepLearning2026_Modeling
```

### 14.2 Install Dependencies

GPU 및 CUDA 환경에 적합한 PyTorch를 설치한 후 나머지 의존성 패키지를 설치한다.

```bash
pip install -r requirements.txt
```

### 14.3 Main Libraries

| Library | Version |
|---|---|
| PyTorch | CUDA 환경에 따라 설치 |
| Transformers | 4.57.1 |
| TRL | 0.24.0 |
| PEFT | 0.17.1 |
| Accelerate | >= 1.10.1 |
| Datasets | >= 3.6.0 |
| Pandas | >= 2.2 |
| NumPy | >= 1.26 |

### 14.4 Prepare Dataset

EDA Repository에서 전처리된 데이터를 확보한 후 다음 경로에 배치한다.

```text
data/
├── train/
│   └── finance_train_messages.jsonl
└── validation/
    └── finance_validation_messages.jsonl
```

Validation 파일은 반드시 정성평가용 105개 문항이 제외된 9,895개 데이터로 구성해야 한다.

최종 평가를 재현하려면 별도의 정량평가 데이터 및 정성평가 Gold/Blind 데이터도 준비해야 한다. 평가 데이터 경로는 최종 평가 노트북의 설정을 확인한다.

### 14.5 Execution Order

다음 순서대로 Jupyter Notebook을 실행한다.

1. `00_inference_debug_final.ipynb`
2. `01_debug_training_final.ipynb`
3. `02_lr_search_revised.ipynb`
4. `03_final_training.ipynb`
5. `04_final_evaluation_final.ipynb`

최종 학습 노트북은 Learning Rate Search 단계에서 생성된 `best_lr.json`을 참조한다.

현재 Repository에는 학습 로그, 평가 결과 및 Adapter 설정 파일이 포함되어 있다. 실제 LoRA Adapter 가중치 파일은 별도로 확보하거나 학습 노트북을 실행하여 생성해야 한다.

---

## 15. Conclusion

본 프로젝트에서는 Qwen3-4B를 기반으로 약 8만 개의 금융 상담 데이터를 활용하여 금융 도메인 특화 sLLM을 구축하였다.

LoRA 기반 Fine-tuning을 통해 전체 파라미터의 약 0.8145%만 학습하였으며, Validation Loss를 2.2356에서 0.9494로 약 57.53% 감소시켰다.

금융 전문 자격시험 기반 객관식 평가에서는 정확도가 55.21%에서 57.29%로 향상되었다. 다만 금융 분야별 성능 변화에는 차이가 존재하였다.

이를 통해 금융 상담 데이터를 활용한 Fine-tuning의 도메인 적응 효과를 확인하였으며, 금융 전문 추론 능력을 강화하기 위해서는 금융 계산 및 Reasoning 중심 데이터의 추가 학습이 필요하다는 연구 가설을 도출하였다.

본 연구의 의의는 금융 특화 sLLM 구축뿐만 아니라 데이터 전처리, 단계적 학습, 하이퍼파라미터 최적화 및 독립적인 성능 평가를 포함하는 체계적인 연구 파이프라인을 구축했다는 점에 있다.

---

## 16. References

- [Qwen3-4B — Hugging Face](https://huggingface.co/Qwen/Qwen3-4B)
- [AI Hub](https://www.aihub.or.kr/)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [Hugging Face TRL](https://github.com/huggingface/trl)
- [DeepLearning2026_EDA](https://github.com/kmuwoolzoq/DeepLearning2026_EDA)
