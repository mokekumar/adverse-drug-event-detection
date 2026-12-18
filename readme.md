# Adverse Drug Event (ADE) Detection System

An end-to-end NLP classification pipeline that detects whether a medical sentence describes an **Adverse Drug Event (`Related`, `1`)** or not (`Not-Related`, `0`), comparing a classical machine learning baseline against a fine-tuned Large Language Model (**Qwen2.5-0.5B-Instruct + LoRA**).

---

## Project Overview

Pharmacovigilance requires identifying drug-related adverse events from clinical text where subtle context (such as timing or cessation) changes the meaning. This project progresses from classical feature engineering to parameter-efficient LLM fine-tuning and probability threshold calibration for real-world hospital deployment.

### Key Techniques
* **Classical Baseline:** TF-IDF vectorization + Logistic Regression
* **LLM Fine-Tuning:** `Qwen/Qwen2.5-0.5B-Instruct` with **LoRA** (`r=8`, `lora_alpha=16`, targeting `q_proj` and `v_proj`)
* **Parameter Efficiency:** Trained only **540,672 / 494,573,440 parameters (0.109%)**
* **Training Setup:** Google Colab (16GB Tesla T4 GPU), 1 epoch, `fp16`, learning rate `2e-4`, batch size `8` with gradient accumulation `2` (~12.5 minutes for 1,103 steps)
* **Dataset:** 17,637 training samples and 5,879 test samples (`train.jsonl` / `test.jsonl`)

---

## Evaluation Results (Test Set: 5,879 Sentences)

| Model | Threshold | Precision (ADE) | Recall (ADE) | F1 Score (ADE) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TF-IDF + Logistic Regression** | Default | 0.77 | 0.87 | **0.82** | Strong, fast classical baseline |
| **Qwen2.5-0.5B + LoRA** | Raw `Related` vs `Not` | 0.64 | **0.93** | 0.76 | Initial uncalibrated token comparison |
| **Qwen2.5-0.5B + LoRA** | `0.40` (Calibrated) | 0.78 | 0.84 | **0.81** | Best balanced F1 score |
| **Qwen2.5-0.5B + LoRA** | `0.30` (Hospital) | 0.73 | **0.87** | 0.80 | Recommended safety-first cutoff |
| **Qwen2.5-0.5B + LoRA** | `0.75` (Strict) | **0.90** | 0.56 | 0.69 | High precision, higher missed ADEs |

### Threshold Sweep (`Qwen2.5-0.5B + LoRA`, Softmax over `" Not"` vs `" Related"`)

* **0.30** → Precision: `0.73` | Recall: `0.87` | F1: `0.80`
* **0.40** → Precision: `0.78` | Recall: `0.84` | F1: `0.81`
* **0.45** → Precision: `0.79` | Recall: `0.81` | F1: `0.80`
* **0.50** → Precision: `0.82` | Recall: `0.77` | F1: `0.79`
* **0.55** → Precision: `0.83` | Recall: `0.74` | F1: `0.79`
* **0.60** → Precision: `0.85` | Recall: `0.71` | F1: `0.77`
* **0.65** → Precision: `0.87` | Recall: `0.67` | F1: `0.76`

**Deployment Takeaway:** In a hospital drug-safety workflow with a **pharmacist-in-the-loop** reviewing flagged alerts, the **`0.30` threshold** is preferred to maximize Recall (`0.87`) and minimize dangerous missed adverse drug events.

---

## Project Structure

```text
drug_safety_project/
├── data/
│   ├── train.jsonl
│   └── test.jsonl
├── models/
│   ├── drug_safety_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── qwen_ade_adapter/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── chat_template.jinja
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── baseline.py
├── improve_baseline.py
├── predict.py
├── predict_qwen.py
└── README.md
