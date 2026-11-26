# Master Thesis Plan v2: Modular vs End-to-End Document Extraction on Edge

**Timeline**: Late November 2026 → End of March 2027 (~18 weeks)

---

## 1. Overview

### 1.1 Title

**"Modular Two-Stage Pipelines vs End-to-End Specialized Models for Document Extraction on Edge: An Empirical Comparison and Decision Framework"**

### 1.2 Problem Statement

Document extraction practitioners face a fundamental choice: (1) build a **modular two-stage pipeline** by combining off-the-shelf OCR and LLM components, or (2) use **end-to-end specialized models** optimized specifically for document parsing. The modular approach offers flexibility and debuggability, while specialized models promise higher accuracy through task-specific optimization. This thesis empirically compares both approaches on edge hardware and develops a decision framework for practitioners.

### 1.3 Research Questions

**RQ1**: *How do modular two-stage pipelines (OCR → LLM) compare to end-to-end specialized models in terms of extraction accuracy, inference latency, and energy consumption on edge hardware?*

**RQ2**: *Under what conditions (document type, image quality, latency budget, need for customization) should practitioners build their own pipeline vs. use specialized models?*

### 1.4 Contributions

1. **Empirical comparison** of modular vs. specialized approaches across multiple dimensions
2. **Decision framework** helping practitioners choose "build vs. buy"
3. **Reproducible benchmarks** on consumer edge hardware (Intel Core Ultra)
4. **Practical guidelines** for edge document AI deployment

---

## 2. Approaches Under Comparison

### Approach A: Modular Two-Stage Pipeline (Build Your Own)

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐      ┌──────────────┐
│   Document  │      │     OCR     │      │     LLM     │      │ Structured   │
│   Image     │ ───► │   (DocTR)   │ ───► │ (Qwen2.5)   │ ───► │    JSON      │
└─────────────┘      └─────────────┘      └─────────────┘      └──────────────┘
                            │                    │
                            ▼                    ▼
                       Swappable            Swappable
                       Inspectable          Customizable
```

**How it works**:
1. **OCR stage**: Extracts raw text from image (e.g., "WALMART\n$12.40\n04/15/2024")
2. **LLM stage**: Receives text + prompt, outputs structured JSON (e.g., `{"store": "WALMART", "total": 12.40}`)

| Component | Model | Size |
|-----------|-------|------|
| OCR | DocTR (db_resnet50 + crnn_vgg16_bn) | ~100MB |
| LLM | Qwen2.5-1.5B-Instruct | ~1.5GB |
| LLM | Qwen2.5-3B-Instruct | ~3GB |

**Characteristics**:

| Aspect | Description |
|--------|-------------|
| **Flexibility** | Swap OCR or LLM independently |
| **Debuggability** | Inspect intermediate OCR output |
| **Customization** | Fine-tune each component separately |
| **Maintenance** | Update components independently |
| **Error propagation** | OCR mistakes cascade to LLM |
| **Inference** | Two passes (potentially higher latency) |

### Approach B: End-to-End Specialized Models (Off-the-Shelf)

```
┌─────────────┐      ┌─────────────────────────────────┐      ┌──────────────┐
│   Document  │      │    Specialized Document Model   │      │ Structured   │
│   Image     │ ───► │         (Black Box)             │ ───► │    JSON      │
└─────────────┘      │                                 │      └──────────────┘
                     │   Internal architecture varies  │
                     │   Optimized end-to-end for task │
                     └─────────────────────────────────┘
```

**How it works**:
1. **Single call**: Model takes image + prompt, outputs structured JSON directly
2. Internal architecture may vary (true VLM, optimized pipeline, etc.) — treated as black box
3. Models optimized specifically for document parsing task

| Model | Size | ParseBench Score |
|-------|------|------------------|
| LightOnOCR-3-0.8B | 0.8B | 75.88 |
| MiniCPM-OCR-1.0 | ~1B | 69.95 |
| PaddleOCR-VL-1.6 | ~1.6B | 70.28 |

**Characteristics**:

| Aspect | Description |
|--------|-------------|
| **Flexibility** | None — take it or leave it |
| **Debuggability** | Low — black box |
| **Customization** | Fine-tune whole model (harder) |
| **Maintenance** | Wait for model updates |
| **Optimization** | End-to-end optimized for task |
| **Inference** | Single call (potentially lower latency) |

### The Core Trade-off

```
        MODULAR                              SPECIALIZED
        (Build)                              (Buy)
           │                                      │
    ┌──────┴──────┐                        ┌──────┴──────┐
    │ Flexibility │                        │  Accuracy   │
    │ Debuggable  │      ◄── vs ──►        │  Optimized  │
    │ Customizable│                        │  Simpler    │
    └─────────────┘                        └─────────────┘
```

---

## 3. Benchmark: ParseBench

### Why ParseBench

| Property | Value |
|----------|-------|
| Documents | Multi-domain (receipts, invoices, forms, scientific, etc.) |
| Diversity | Various layouts, fonts, languages |
| Ground Truth | High-quality structured annotations |
| Leaderboard | Active competition with SOTA models |
| Relevance | Designed specifically for document parsing evaluation |

**Advantages over SROIE**:
- More diverse document types → better generalization
- Modern benchmark → results comparable to SOTA
- Active leaderboard → credibility for thesis findings

### Model Selection from ParseBench Leaderboard (<3B params)

| Rank | Model | Size | Score | Use in Thesis |
|------|-------|------|-------|---------------|
| 2 | LightOnOCR-3-0.8B | 0.8B | 75.88 | ✅ Smallest + high score |
| 6 | PaddleOCR-VL-1.6 | ~1.6B | 70.28 | ✅ VL model, easy conversion |
| 7 | MiniCPM-OCR-1.0 | ~1B | 69.95 | ✅ Small, efficient |
| — | DocTR + Qwen2.5 | ~1.7B | ? | ✅ Two-stage baseline |

### Evaluation Methodology: Hybrid Approach

**Principle**: Use ParseBench for accuracy (credibility), add custom metrics for performance.

```
┌─────────────────────────────────────────────────────────────────┐
│                    Your Benchmark Pipeline                       │
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Your Code   │    │  ParseBench  │    │    Your Code     │  │
│  │              │    │              │    │                  │  │
│  │  - Timing    │    │  - Accuracy  │    │  - Combine       │  │
│  │  - Energy    │───►│  - F1 Score  │───►│  - Report        │  │
│  │  - Batching  │    │  - Precision │    │  - Visualize     │  │
│  │  - Memory    │    │  - Recall    │    │                  │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

| Metric | Source | Reason |
|--------|--------|--------|
| **Accuracy (F1)** | ParseBench evaluate() | Comparable to leaderboard |
| **Latency** | Custom wrapper | ParseBench doesn't measure |
| **Throughput** | Custom wrapper | Batching not in ParseBench |
| **Energy** | Custom (Intel RAPL) | ParseBench doesn't measure |
| **Memory** | Custom (psutil) | ParseBench doesn't measure |

### Data Sampling Strategy

| Phase | Documents | Configs | Purpose | Est. Time |
|-------|-----------|---------|---------|-----------|
| Phase 1 | 150 | All 10 | Configuration selection | ~8h |
| Phase 2 | 450 | Top 6 | Statistical validation | ~12h |
| **Total** | | | | **~20h** |

---

## 4. Experimental Design

### 4.1 Independent Variables

| Variable | Levels |
|----------|--------|
| **Approach** | Modular (OCR+LLM), End-to-End Specialized |
| **Model Size** | Small (~2B params), Large (~7B params) |
| **Quantization** | FP16 (primary), INT8 (reference) |
| **Batch Size** | 1 (baseline), 4 (throughput-optimized) |
| **Device** | iGPU (primary), CPU (reference) |
| **Image Quality** | Clean, Degraded (blur, rotation, compression) |

> **Design Decision**: Based on preliminary benchmarks, FP16 with batching on iGPU provides optimal throughput on Intel Core Ultra hardware. INT4 is excluded as FP16 leverages iGPU's native precision support better.

### 4.2 Dependent Variables

| Metric | Description | Tool |
|--------|-------------|------|
| **Extraction F1** | Field-level accuracy vs ground truth | Custom eval script |
| **Latency** | Per-document time (p50, p95, p99) | Python time profiling |
| **Throughput** | Documents per minute (with batching) | Batch timing |
| **Energy** | Power consumption per document | Intel RAPL / PowerTOP |
| **Memory** | Peak RAM/VRAM usage | psutil / intel_gpu_top |

### 4.3 Configuration Matrix

**End-to-End Specialized Models** (from ParseBench leaderboard):

| # | Model | Size | ParseBench | Quant | Batch | Device |
|---|-------|------|------------|-------|-------|--------|
| 1 | LightOnOCR-3-0.8B | 0.8B | 75.88 | FP16 | 1 | iGPU |
| 2 | LightOnOCR-3-0.8B | 0.8B | 75.88 | FP16 | 4 | iGPU |
| 3 | MiniCPM-OCR-1.0 | ~1B | 69.95 | FP16 | 1 | iGPU |
| 4 | MiniCPM-OCR-1.0 | ~1B | 69.95 | FP16 | 4 | iGPU |
| 5 | PaddleOCR-VL-1.6 | ~1.6B | 70.28 | FP16 | 1 | iGPU |
| 6 | PaddleOCR-VL-1.6 | ~1.6B | 70.28 | FP16 | 4 | iGPU |

**Modular Two-Stage Pipelines** (build your own):

| # | OCR | LLM | Total Size | Quant | Batch | Device |
|---|-----|-----|------------|-------|-------|--------|
| 7 | DocTR | Qwen2.5-1.5B | ~1.6B | FP16 | 1 | iGPU |
| 8 | DocTR | Qwen2.5-1.5B | ~1.6B | FP16 | 4 | iGPU |
| 9 | DocTR | Qwen2.5-3B | ~3.1B | FP16 | 1 | iGPU |
| 10 | DocTR | Qwen2.5-3B | ~3.1B | FP16 | 4 | iGPU |

**Total**: 10 configurations

### Model Size Comparison

```
End-to-End Specialized:
  LightOnOCR     ████░░░░░░  0.8B  (ParseBench: 75.88)
  MiniCPM-OCR    █████░░░░░  1.0B  (ParseBench: 69.95)
  PaddleOCR-VL   ████████░░  1.6B  (ParseBench: 70.28)

Modular Two-Stage:
  DocTR+Qwen1.5B ████████░░  ~1.6B (ParseBench: ?)
  DocTR+Qwen3B   ██████████████░  ~3.1B (ParseBench: ?)
```

> **Key Question**: Can the modular approach (DocTR + Qwen2.5) match the specialized models' ParseBench scores? This is what your thesis will answer.

### 4.4 Data Sampling Strategy

Due to computational constraints, we use a **two-phase evaluation**:

**Phase 1: Configuration Selection** (Quick Sweep)
- **Documents**: 150 (50 receipts, 50 invoices, 50 forms)
- **Configurations**: All 12
- **Purpose**: Identify Pareto-optimal configurations
- **Estimated time**: ~8 hours

**Phase 2: Statistical Validation** (Deep Dive)
- **Documents**: 450 (150 per document type)
- **Configurations**: Top 6 from Phase 1
- **Purpose**: Full statistical analysis with confidence intervals
- **Estimated time**: ~12 hours

**Total inference runs**:
```
Phase 1: 12 configs × 150 docs = 1,800 runs
Phase 2:  6 configs × 450 docs = 2,700 runs
Total: 4,500 runs (~20 hours)
```

### 4.5 Batching Strategy

**Modular Two-Stage Batching**:
```python
# OCR stage: batch multiple images
images_batch = [img1, img2, img3, img4]
ocr_results = doctr_model(images_batch)  # Parallel OCR

# LLM stage: batch text inputs
texts_batch = [ocr_text1, ocr_text2, ocr_text3, ocr_text4]
extractions = llm_model.generate(texts_batch)  # Batched inference
```

**End-to-End Specialized Batching**:
```python
# Single call: batch image-text pairs
inputs_batch = [
    (img1, prompt), (img2, prompt), 
    (img3, prompt), (img4, prompt)
]
extractions = specialized_model.generate(inputs_batch)  # Batched inference
```

**Metrics with Batching**:
- **Latency**: Time for entire batch / batch_size (per-document)
- **Throughput**: Documents processed per minute (batch benefits visible here)

---

## 5. Experiments

### Experiment 1: Accuracy Comparison

**Objective**: Compare extraction accuracy (batch size does not affect accuracy, so test with bs=1)

**Protocol**:
1. Run all 12 configurations on Phase 1 data (150 docs)
2. Calculate per-field F1 scores
3. Aggregate by document type
4. Deep dive on top configs with Phase 2 data (450 docs)

**Key Question**: Can modular pipelines match specialized models optimized for this task?

**Analysis**:
- Overall accuracy: Modular vs Specialized
- Per-document-type breakdown
- Error type analysis (OCR errors in modular vs specialized model errors)
- Impact of model size on accuracy

**Expected Output**:
```
| Approach     | Model            | Receipt F1 | Invoice F1 | Form F1 | Overall |
|--------------|------------------|------------|------------|---------|---------|
| Modular      | DocTR+Qwen-1.5B  | 0.85       | 0.80       | 0.78    | 0.81    |
| Modular      | DocTR+Qwen-3B    | 0.88       | 0.84       | 0.82    | 0.85    |
| Specialized  | LightOnOCR-0.8B  | 0.90       | 0.87       | 0.86    | 0.88    |
| Specialized  | MiniCPM-OCR-1.0  | 0.86       | 0.83       | 0.82    | 0.84    |
| Specialized  | PaddleOCR-VL-1.6 | 0.87       | 0.84       | 0.83    | 0.85    |
```

**Hypothesis**: Specialized models outperform modular, especially on complex layouts where end-to-end optimization helps

---

### Experiment 2: Robustness to Image Degradation

**Objective**: Test which architecture is more robust to poor image quality

**Degradation Levels**:

| Degradation | Levels |
|-------------|--------|
| Gaussian Blur | σ = 0, 1, 2, 3 |
| Rotation | 0°, ±5°, ±10° |
| JPEG Compression | Q = 100, 70, 50, 30 |
| Combined | Mix of above |

**Protocol**:
1. Apply degradation to test images
2. Run best config from each architecture
3. Measure accuracy drop

**Analysis**:
- Accuracy vs degradation curves
- Crossover point (where one beats the other)
- Which architecture fails gracefully?

**Expected Output**: Degradation curves showing which approach is more robust to image quality

---

### Experiment 3: Latency & Throughput Profiling

**Objective**: Compare inference speed and batching benefits on iGPU

**Protocol**:
1. Warm-up runs (5 iterations)
2. Timed runs (50 iterations per config)
3. Test batch sizes: 1 and 4
4. Record per-document latency and batch throughput

**Metrics**:
- **Latency (bs=1)**: Time per single document (p50, p95, p99)
- **Throughput (bs=4)**: Documents per minute with batching
- **Batching Speedup**: Throughput(bs=4) / Throughput(bs=1)

**Modular Breakdown**:
```
Total = OCR_batch_time + LLM_batch_time + overhead
Per-doc = Total / batch_size
```

**Specialized Breakdown**:
```
Total = Model_batch_time
Per-doc = Total / batch_size
```

**Key Questions**:
- Does batching benefit specialized models as much as modular?
- Which approach has better iGPU utilization?
- What's the latency-throughput tradeoff?

**Expected Output**:
```
| Approach    | Model            | Batch | Latency/doc (ms) | Throughput (doc/min) | iGPU % |
|-------------|------------------|-------|------------------|----------------------|--------|
| Modular     | DocTR+Qwen-1.5B  | 1     | 800              | 75                   | 45%    |
| Modular     | DocTR+Qwen-1.5B  | 4     | 500              | 120                  | 85%    |
| Specialized | LightOnOCR-0.8B  | 1     | 600              | 100                  | 50%    |
| Specialized | LightOnOCR-0.8B  | 4     | 400              | 150                  | 90%    |
| Specialized | MiniCPM-OCR-1.0  | 1     | 900              | 67                   | 55%    |
| Specialized | MiniCPM-OCR-1.0  | 4     | 550              | 109                  | 88%    |
```

**Hypothesis**: Smaller specialized models (LightOnOCR) may be fastest; modular competes on flexibility

---

### Experiment 4: Energy Consumption

**Objective**: Compare power efficiency

**Methodology**:
- Use Intel RAPL (Running Average Power Limit) for CPU energy
- Use Intel GPU metrics for iGPU
- Measure over sustained inference (100 documents)

**Metrics**:
- Energy per document (Joules)
- Power draw during inference (Watts)
- Energy-accuracy tradeoff

**Analysis**:
- Energy efficiency: accuracy per Joule
- Best config for battery-powered edge devices

---

### Experiment 5: Sustained Throughput & Scalability

**Objective**: Test sustained performance and memory stability with batching

**Protocol**:
1. Process 100 documents continuously (sustained workload)
2. Test with optimal batch size from Experiment 3
3. Monitor for memory leaks, thermal throttling

**Metrics**:
- Sustained throughput (documents/minute over 100 docs)
- Memory growth over time (leak detection)
- Thermal behavior (throttling?)
- First-doc vs last-doc latency (degradation?)

**Key Questions**:
- Can iGPU sustain batched throughput without throttling?
- Any memory accumulation issues with specialized models?
- Is modular approach more stable for long-running workloads?

**Expected Output**:
```
| Approach    | Model            | Batch | Sustained (doc/min) | Memory Growth | Throttling |
|-------------|------------------|-------|---------------------|---------------|------------|
| Modular     | DocTR+Qwen-1.5B  | 4     | 115 (stable)        | +50MB         | None       |
| Specialized | LightOnOCR-0.8B  | 4     | 140 (stable)        | +80MB         | None       |
| Specialized | MiniCPM-OCR-1.0  | 4     | 100 (stable)        | +120MB        | Minor      |
```

---

## 6. Decision Framework (RQ2)

Based on experimental results, develop a "Build vs Buy" decision tree:

```
                     Document Extraction Task
                               │
                               ▼
                  ┌────────────────────────┐
                  │  Need customization?   │
                  └────────────────────────┘
                      │              │
                     Yes             No
                      │              │
                      ▼              ▼
              ┌──────────────┐  ┌───────────────────┐
              │   MODULAR    │  │ Accuracy critical │
              │  (can swap   │  │    (>90% F1)?     │
              │  components) │  └───────────────────┘
              └──────────────┘       │          │
                                    Yes         No
                                     │          │
                                     ▼          ▼
                              ┌───────────┐ ┌──────────────┐
                              │END-TO-END │ │   Latency    │
                              │Specialized│ │  critical?   │
                              │(LightOnOCR│ └──────────────┘
                              │ etc.)     │      │      │
                              └───────────┘     Yes     No
                                                 │      │
                                                 ▼      ▼
                                           ┌────────┐ ┌────────┐
                                           │MODULAR │ │EITHER  │
                                           │(faster)│ │ works  │
                                           └────────┘ └────────┘
```

**Framework Dimensions**:

| Factor | Modular Two-Stage | End-to-End Specialized |
|--------|-------------------|------------------------|
| **Need customization** | ✅ Preferred | ❌ Not possible |
| **Need debuggability** | ✅ Can inspect OCR | ❌ Black box |
| **Maximum accuracy** | ❌ May trail | ✅ Optimized for task |
| **Latency critical** | ✅ Often faster | ❌ May be slower |
| **Maintenance** | Update parts separately | Wait for model release |
| **Domain adaptation** | Fine-tune LLM easily | Fine-tune whole model |
| **New document types** | Adjust prompt only | May need retraining |

**The "Build vs Buy" Question**:

| Scenario | Recommendation | Reason |
|----------|----------------|--------|
| Prototyping/experimenting | Modular | Flexibility to iterate |
| Production, accuracy critical | Specialized | Higher benchmark scores |
| Custom document types | Modular | Easy prompt engineering |
| Resource constrained | Depends | Test both (your thesis!) |
| Need explainability | Modular | Can inspect OCR output |
| Black box acceptable | Specialized | Simpler deployment |

**Deliverable**: Decision matrix + flowchart + configuration lookup table

---

## 7. Hardware Setup

### Edge Device

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core Ultra 7 265 |
| iGPU | Intel Arc (integrated) |
| NPU | Intel AI Boost (if supported) |
| RAM | 32GB DDR5 |
| Storage | NVMe SSD |

### Software Stack

| Layer | Technology |
|-------|------------|
| OS | Ubuntu 22.04 / Windows 11 WSL2 |
| Runtime | OpenVINO 2024.x + OpenVINO GenAI |
| Inference | Direct Python (openvino_genai.LLMPipeline) |
| OCR | DocTR with OpenVINO backend |
| Metrics | Intel RAPL (energy), psutil (memory), intel_gpu_top (iGPU) |
| Profiling | Python time module, custom batch timing |

> **Note**: No model server (OVMS) needed — direct inference provides cleaner benchmarking with less overhead.

---

## 8. Timeline (18 Weeks)

### Phase 1: Setup (Weeks 1-3)
**Nov 23 - Dec 13**

| Week | Tasks | Deliverable |
|------|-------|-------------|
| 1 | Environment setup, model downloads | Dev environment ready |
| 2 | Two-Stage pipeline (DocTR → Qwen) working | Pipeline A functional |
| 3 | VLM pipeline (Qwen2-VL) working | Pipeline B functional |

### Phase 2: Dataset & Tooling (Week 4)
**Dec 14 - Dec 20**

| Tasks |
|-------|
| Download ParseBench, prepare subset |
| Build evaluation script (F1 calculation) |
| Build profiling scripts (latency, energy) |
| Verify both pipelines on sample data |

### Holiday Buffer (Weeks 5-6)
**Dec 21 - Jan 3**

- Light work, documentation
- Read related work
- Write background chapter draft

### Phase 3: Experiments (Weeks 7-11)
**Jan 4 - Feb 7**

| Week | Focus |
|------|-------|
| 7 | Experiment 1: Accuracy comparison (all 16 configs) |
| 8 | Experiment 2: Robustness testing (degradation) |
| 9 | Experiment 3: Latency profiling |
| 10 | Experiment 4: Energy measurement |
| 11 | Experiment 5: Throughput + decision framework development |

### Phase 4: Writing (Weeks 12-16)
**Feb 8 - Mar 14**

| Week | Chapter |
|------|---------|
| 12 | Introduction + Background + Related Work |
| 13 | Methodology (architectures, dataset, setup) |
| 14 | Results: Accuracy + Robustness |
| 15 | Results: Latency + Energy + Decision Framework |
| 16 | Discussion + Conclusion + Full draft review |

### Phase 5: Revision (Weeks 17-18)
**Mar 15 - Mar 31**

| Week | Focus |
|------|-------|
| 17 | Advisor feedback, revisions |
| 18 | Final polish, submission |

---

## 9. Thesis Structure

| Chapter | Content | Pages |
|---------|---------|-------|
| 1. Introduction | Problem ("Build vs Buy"), motivation, RQs, contributions | 5 |
| 2. Background | Document AI, OCR, LLMs, specialized models, OpenVINO, edge computing | 12 |
| 3. Related Work | Existing comparisons, document extraction methods, ParseBench | 6 |
| 4. Methodology | Modular vs Specialized approaches, models, dataset, metrics, hardware | 10 |
| 5. Results | Experiments 1-5: accuracy, robustness, latency, energy, throughput | 18 |
| 6. Decision Framework | "Build vs Buy" framework development, validation, guidelines | 8 |
| 7. Discussion | Findings, when to use each approach, limitations, future work | 6 |
| 8. Conclusion | Summary, contributions, recommendations | 3 |
| References | | 4 |
| Appendix | Configs, full results tables, code snippets | 5 |
| **Total** | | **~77** |

---

## 10. Expected Findings (Hypotheses)

| Hypothesis | Expected Result |
|------------|-----------------|
| H1: Specialized models more accurate | Leaderboard models (70-76 score) beat modular on accuracy |
| H2: Modular faster per-document | Two-stage ~20-40% lower latency for single documents |
| H3: Batching benefits both | With bs=4 on iGPU, both approaches improve significantly |
| H4: Specialized more robust | Handle blur/rotation better (optimized end-to-end) |
| H5: Modular more energy efficient | Can use smaller LLM = lower energy per document |
| H6: No universal winner | Different scenarios favor different approaches |

**Key Research Questions**:

1. **Can Modular compete on accuracy?**
   - Leaderboard specialized models score 70-76
   - Can DocTR + Qwen2.5 match this?
   - What's the accuracy gap? 5%? 10%? 20%?

2. **Is the accuracy gap worth the trade-offs?**
   - If specialized is 5% more accurate but less flexible, when is it worth it?
   - What if modular is faster? Does speed compensate for accuracy?

3. **Does batching change the equation?**
   - Specialized models might batch better (single optimized model)
   - Or modular might parallelize OCR + LLM stages better

4. **What's the flexibility worth?**
   - Modular lets you swap components, inspect intermediate output
   - How do you quantify this value?

**Expected Decision Framework**:

| Scenario | Recommended | Reason |
|----------|-------------|--------|
| Need to debug/inspect | **Modular** | Can see OCR output |
| Need max accuracy | **Specialized** | Leaderboard-optimized |
| Custom prompts/fields | **Modular** | Easy to modify LLM prompt |
| Latency critical (bs=1) | **Modular** | Often faster |
| Black box acceptable | **Specialized** | Simpler to deploy |
| Frequent updates needed | **Modular** | Swap components easily |
| Energy constrained | **Test both** | Your thesis will answer! |

---

## 11. Risk Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Qwen2-VL OpenVINO export fails | High | Use Transformers + ONNX Runtime as fallback |
| 7B models too slow on edge | Medium | Focus on 2B/1.5B, include 7B as reference only |
| ParseBench access issues | Medium | Fallback to SROIE + FUNSD combination |
| Energy measurement unreliable | Low | Use relative comparisons, multiple runs |
| Timeline slips | Medium | Decision framework can be simplified if needed |

---

## 12. Minimum Viable Thesis

If time runs short:

1. **Must have**: Both pipelines working, Experiment 1 (accuracy), Experiment 3 (latency)
2. **Should have**: Experiment 2 (robustness), basic decision framework
3. **Nice to have**: Experiment 4 (energy), Experiment 5 (throughput), detailed framework

**Minimum deliverable**: Accuracy + latency comparison with simple guidelines

---

## 13. Code Structure

```
thesis/
├── src/
│   ├── models/
│   │   ├── base.py                # Common interface for all models
│   │   ├── modular/               # Modular two-stage approach
│   │   │   ├── pipeline.py        # DocTR → Qwen pipeline
│   │   │   ├── ocr.py             # DocTR wrapper
│   │   │   └── llm.py             # Qwen2.5 wrapper
│   │   └── specialized/           # End-to-end specialized models
│   │       ├── lighton_ocr.py     # LightOnOCR-3-0.8B
│   │       ├── minicpm_ocr.py     # MiniCPM-OCR-1.0
│   │       └── paddleocr_vl.py    # PaddleOCR-VL-1.6
│   ├── evaluation/
│   │   ├── parsebench_wrapper.py  # Wrapper around ParseBench metrics
│   │   ├── latency.py             # Per-doc and batch timing
│   │   ├── throughput.py          # Documents/minute calculation
│   │   ├── energy.py              # Intel RAPL energy measurement
│   │   └── combined.py            # Combines all metrics
│   ├── data/
│   │   ├── parsebench_loader.py   # ParseBench dataset loader
│   │   ├── sampling.py            # Stratified sampling for phases
│   │   └── degradation.py         # Image degradation functions
│   └── utils/
│       ├── prompts.py             # Extraction prompts
│       ├── batch_utils.py         # Batching helpers
│       └── openvino_utils.py      # Model loading utilities
├── models/                        # Downloaded/converted models
│   ├── modular/
│   │   ├── doctr/                 # DocTR OCR models
│   │   ├── qwen2.5-1.5b-fp16/     # LLM (smaller)
│   │   └── qwen2.5-3b-fp16/       # LLM (larger)
│   └── specialized/
│       ├── lighton-ocr-0.8b/      # Highest score, smallest
│       ├── minicpm-ocr-1.0/       # Small, efficient
│       └── paddleocr-vl-1.6/      # Paddle ecosystem
├── scripts/
│   ├── download_models.py         # Download & convert all models
│   ├── run_phase1.py              # Quick sweep (all 10 configs, 150 docs)
│   ├── run_phase2.py              # Deep dive (top 6 configs, 450 docs)
│   ├── run_experiment1.py         # Accuracy benchmark
│   ├── run_experiment2.py         # Robustness benchmark
│   ├── run_experiment3.py         # Latency + throughput benchmark
│   ├── run_experiment4.py         # Energy benchmark
│   └── run_experiment5.py         # Sustained throughput benchmark
├── results/
│   ├── phase1/                    # Quick sweep results
│   ├── phase2/                    # Deep dive results
│   └── figures/                   # Generated charts
├── notebooks/
│   ├── analysis.ipynb             # Results analysis & visualization
│   └── decision_framework.ipynb   # "Build vs Buy" framework
└── configs/
    └── experiment_configs.yaml    # All configuration definitions
```

---

## 14. Success Criteria

| Criterion | Target |
|-----------|--------|
| Both pipelines functional | Process documents end-to-end |
| Experiments complete | At least Exp 1, 2, 3 with valid data |
| Statistical validity | Sufficient samples for significance |
| Decision framework | Actionable guidelines |
| Thesis quality | Clear writing, reproducible results |
| Novel contribution | Insights beyond "X is faster than Y" |

---

## 15. Getting Started (Week 1)

```bash
# Day 1: Environment Setup
mkdir -p ~/thesis/{src,models,data,results,scripts}
cd ~/thesis
python -m venv venv && source venv/bin/activate
pip install openvino optimum[openvino] transformers torch

# Day 2: Download ParseBench Dataset
# (Check ParseBench repo for exact download instructions)
git clone https://github.com/parsebench/parsebench.git
pip install -e parsebench/

# Day 3: Download/Convert Two-Stage Models

# DocTR OCR (with OpenVINO backend)
pip install "python-doctr[openvino]"

# Qwen2.5-1.5B for LLM stage (FP16 for iGPU)
optimum-cli export openvino \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --weight-format fp16 \
    models/qwen2.5-1.5b-fp16

# Qwen2.5-3B for LLM stage (FP16 for iGPU)
optimum-cli export openvino \
    --model Qwen/Qwen2.5-3B-Instruct \
    --weight-format fp16 \
    models/qwen2.5-3b-fp16

# Day 4: Download/Convert VLM Models (from ParseBench leaderboard)

# Option 1: LightOnOCR-3-0.8B (smallest, score 75.88)
# Check: https://huggingface.co/lightonai/LightOnOCR-3-0.8B
huggingface-cli download lightonai/LightOnOCR-3-0.8B --local-dir models/lighton-ocr-hf
optimum-cli export openvino \
    --model models/lighton-ocr-hf \
    --weight-format fp16 \
    --trust-remote-code \
    models/lighton-ocr-0.8b

# Option 2: MiniCPM-OCR-1.0 (score 69.95)
# Check: https://huggingface.co/openbmb/MiniCPM-OCR-1.0
huggingface-cli download openbmb/MiniCPM-OCR-1.0 --local-dir models/minicpm-ocr-hf
optimum-cli export openvino \
    --model models/minicpm-ocr-hf \
    --weight-format fp16 \
    --trust-remote-code \
    models/minicpm-ocr-1.0

# Option 3: PaddleOCR-VL-1.6 (score 70.28)
# Check PaddlePaddle docs for conversion to OpenVINO

# Day 5: Verify Setup

# Check iGPU availability
python -c "
from openvino import Core
core = Core()
print('Available devices:', core.available_devices)
print('GPU available:', 'GPU' in core.available_devices)
"

# Test DocTR
python -c "
from doctr.models import ocr_predictor
model = ocr_predictor(pretrained=True)
print('DocTR ready')
"

# Test LLM on iGPU
python -c "
from openvino_genai import LLMPipeline
pipe = LLMPipeline('models/qwen2.5-1.5b-fp16', 'GPU')
result = pipe.generate('Hello', max_new_tokens=20)
print(f'LLM on iGPU works: {result}')
"

# Test ParseBench evaluation
python -c "
from parsebench import load_dataset, evaluate
dataset = load_dataset('test', limit=5)
print(f'ParseBench loaded: {len(dataset)} samples')
"
```

> **Note**: Model availability and export commands may vary. Check HuggingFace pages for each model before downloading. Some models may require `--trust-remote-code` flag.

---

## 16. Key Differentiator

**What makes this thesis valuable**:

1. **Practical framing**: "Build vs Buy" — a real decision practitioners face
2. **Uses SOTA models**: Compares against ParseBench leaderboard models
3. **Fair comparison**: Models of similar size (~1-1.6B) for apples-to-apples
4. **Edge focus**: Intel Core Ultra hardware, real deployment constraints
5. **Comprehensive metrics**: Accuracy (via ParseBench) + latency + energy + throughput
6. **Actionable output**: Decision framework, not just benchmark numbers
7. **Reproducible**: ParseBench standard evaluation, open models

**Research Contribution**:

| What Others Have Done | What This Thesis Adds |
|----------------------|----------------------|
| Benchmark individual models | Compare **approaches** (Modular vs Specialized) |
| Focus on accuracy only | Multi-dimensional: **accuracy + latency + energy** |
| Test on cloud/datacenter | Test on **edge hardware** with real constraints |
| Report numbers | Develop **"Build vs Buy" decision framework** |
| Assume one-size-fits-all | Identify **when each approach wins** |

**The Practitioner's Question This Thesis Answers**:

> *"Should I build my own document extraction pipeline by combining OCR + LLM, or should I use an off-the-shelf specialized model from the leaderboard?"*

**One-sentence pitch**:
> "This thesis empirically compares modular two-stage pipelines against end-to-end specialized models for document extraction on edge hardware, providing a decision framework for when to build vs. when to buy."
