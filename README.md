# QML_Project_Diabetic_Retinopathy

This repository contains the implementation and experimental results for our Quantum Machine Learning project on diabetic retinopathy classification under domain shift.

The project investigates whether a Variational Quantum Classifier (VQC) can adapt to a new clinical population using fewer ophthalmologist-labelled retinal images compared with classical machine-learning models.

The project uses:
- MMRDR-CFP as the public retinal image dataset.
- DFPD as the external local clinical dataset.
- ResNet18 for image representation and feature extraction.
- Classical machine-learning models and an 8-qubit Variational Quantum Classifier for classification.

## Dataset and Experiment Resources

### Google Drive Folders

- **MMRDR-CFP – 2.8K images:**  
  https://drive.google.com/drive/folders/1hr983pZ3Yt52Kbqwqcdhla9dRfBgeh5X

- **MMRDR-CFP – 11.1K images:**  
  https://drive.google.com/drive/folders/1ytnVsUmdy8fQm3kGfgJuTDpRQOSjZUlK

- **DFPD – External dataset (256-image collection):**  
  https://drive.google.com/drive/folders/117dcw4fLkR1CKdGEGM2chejQQbxG6838

The `FEATURES`, `RESULTS`, and `SPLITS` folders contain CSV files and other outputs generated during the experiments.

---

# Part 1 – Dataset Preparation, ResNet18 Training & Feature Extraction

This part focused on preparing the MMRDR-CFP colour fundus image dataset, training a ResNet18-based model, and extracting compact image features for downstream classical and quantum machine-learning models.

## Dataset Preparation – MMRDR-CFP

- Matched **11,118 images** with their corresponding dataset annotations.
- Preserved the official training and testing split.
- Divided the official training set into:
  - Training: 7,114 images
  - Validation: 1,779 images
  - Official testing: 2,225 images
- Used stratified splitting with `random_state=42`.
- Applied RGB conversion, resizing to 224 × 224 pixels, and ImageNet normalization.
- Applied random horizontal flipping during training.

## ResNet18 Model Training

An ImageNet-pretrained ResNet18 was adapted for five-class diabetic retinopathy grading.

**Architecture:**

`Input Image → ResNet18 → 512 Features → 8-Dimensional Bottleneck → 5-Class Classifier`

**Training configuration:**

| Setting | Configuration |
|---|---|
| Architecture | ResNet18 (ImageNet pretrained) |
| Output classes | 5 (DR grades 0–4) |
| Feature dimension | 8 |
| Batch size | 32 |
| Epochs | 5 |
| Optimizer | AdamW |
| Loss function | Weighted Cross-Entropy |
| Backbone learning rate | `1e-5` |
| Bottleneck and classifier learning rate | `1e-3` |
| Weight decay | `1e-4` |

The best checkpoint was selected using validation loss, with a minimum validation loss of **0.7973 at epoch 4**.

**Protocol deviation:** The implemented experiment fine-tuned all ResNet18 backbone layers using 7,114 training images. This differs from the original proposal, which specified a frozen backbone and a 2,000-image subset. This difference should be considered when interpreting the final experimental results.

## Feature Extraction

The trained model was used to extract eight-dimensional feature representations for the three MMRDR-CFP splits.

| Dataset Split | Feature Shape |
|---|---|
| Training | `(7114, 8)` |
| Validation | `(1779, 8)` |
| Testing | `(2225, 8)` |

These extracted features were used as inputs for the classical machine-learning baselines and the quantum model.

---

# Part 2 – Classical Machine Learning Baselines

Four classical models were implemented to provide comparison baselines for the quantum machine-learning approach.

| Model | Description |
|---|---|
| B1 | Logistic Regression |
| B2 | Parameter-Matched MLP |
| B3 | RBF Support Vector Machine |
| B4 | Fourier-Feature Logistic Regression |

The B2 MLP contained 31 trainable parameters, closely matching the VQC model's 32 trainable parameters.

B4 used a Fourier-feature representation based on the allowed frequency grid `{−1, 0, +1}⁸`.

## MMRDR-CFP Test Results

The models were evaluated on the official MMRDR-CFP test set using referable diabetic retinopathy as the primary binary endpoint (grade ≥ 2).

| Model | AUC | Sensitivity | Specificity | ECE | QWK |
|---|---:|---:|---:|---:|---:|
| B1 – Logistic Regression | 0.9342 | 0.8040 | 0.8944 | 0.0309 | 0.8097 |
| B2 – Parameter-Matched MLP | 0.9372 | 0.8320 | 0.8938 | 0.0704 | N/A |
| B3 – RBF-SVM | 0.9335 | 0.8180 | 0.8913 | 0.0389 | 0.8105 |
| B4 – Fourier Logistic Regression | **0.9378** | 0.8243 | **0.8951** | 0.0684 | N/A |

B4 achieved the highest AUC on the MMRDR-CFP test set, while B2 achieved the highest sensitivity among the four baselines.

---

# External Validation – DFPD Dataset

The trained feature extractor and classical models were evaluated on the external DFPD colour fundus image dataset.

## Annotation Cleaning and Image Matching

- Initial image collection: 255 candidate images.
- Valid labelled images after annotation cleaning and image matching: **253**.
- Five unavailable images and two rows without usable DR grades were excluded.
- Valid grade distribution:

| DR Grade | Images |
|---|---:|
| Grade 0 | 113 |
| Grade 1 | 59 |
| Grade 2 | 39 |
| Grade 3 | 18 |
| Grade 4 | 24 |
| **Total** | **253** |

## Zero-Shot Evaluation

The four classical models were evaluated on all 253 valid DFPD images without local adaptation.

| Model | AUC | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| B1 – Logistic Regression | 0.9360 | 0.8419 | 85.19% | 83.72% |
| B2 – Parameter-Matched MLP | 0.9496 | 0.8854 | 76.54% | 94.19% |
| B3 – RBF-SVM | 0.9410 | 0.8458 | 85.19% | 84.30% |
| B4 – Fourier Logistic Regression | **0.9500** | 0.8221 | **96.30%** | 75.58% |

These results represent zero-shot evaluation on all 253 valid labelled images, before local-label adaptation.

---

# Local-Label Adaptation Experiments – Classical Models

To investigate adaptation under limited local supervision, the DFPD dataset was divided into:

- Adaptation pool: 177 images
- Fixed evaluation set: 76 images

The classical experiments used three adaptation budgets:

- 25 labelled images
- 50 labelled images
- 100 labelled images

Each budget was evaluated across **20 stratified random draws**, using the same fixed 76-image evaluation set.

## Mean AUC Results

| Model | 25 Labels | 50 Labels | 100 Labels |
|---|---:|---:|---:|
| B1 – Logistic Regression | 0.9334 | 0.9341 | 0.9348 |
| B2 – Parameter-Matched MLP | 0.9189 | 0.9390 | 0.9370 |
| B3 – RBF-SVM | 0.9422 | 0.9433 | 0.9440 |
| B4 – Fourier Logistic Regression | **0.9497** | **0.9500** | **0.9509** |

B4 achieved the highest mean AUC across all three adaptation budgets. B3 also showed consistent improvement as the number of local labels increased.

---

# Quantum vs Classical Integration

The final integration notebook, `P5_Quantum_Classical_Integration_and_Final_Analysis.ipynb`, combines the P4 local adaptation results from the classical and quantum workflows.

**P2 and P4 are separate experiments and must not be mixed:**

- **P2:** The original DFPD external validation and historical fixed-evaluation adaptation experiment. It uses an adaptation pool of 177 images and a fixed evaluation set of 76 images.
- **P4:** The newer shared-split local low-label adaptation experiment. It uses 252 labelled local images and the authoritative `local_adaptation_splits.csv` file. The exact same adaptation/evaluation assignments are used by all classical models and the VQC.

The P4 mean AUC results are shown below.

| Model | 25 Labels | 50 Labels | 100 Labels |
|---|---:|---:|---:|
| Logistic Regression | 0.909292 | 0.906352 | 0.914573 |
| RBF-SVM | 0.898091 | 0.902712 | 0.899169 |
| Matched MLP | 0.870842 | 0.899932 | 0.920478 |
| Fourier Logistic | 0.893737 | 0.904427 | 0.917498 |
| **Ry VQC** | **0.925166** | **0.926625** | **0.922446** |

The paired analysis compares the VQC and each classical model on the same 20 draws for each label budget. Delta AUC is calculated as `VQC AUC − Classical AUC`, with 10,000 paired bootstrap resamples and random seed 42.

The VQC's advantage was supported against all four classical baselines at 25 and 50 labels. At 100 labels, the advantage was supported against Logistic Regression and RBF-SVM, but was not statistically established against the Matched MLP or Fourier Logistic Regression because those confidence intervals included zero.

This P4 paired comparison is the controlled head-to-head analysis. The historical P2 results remain useful for their original external-validation and fixed-evaluation questions, but are not part of the P4 paired comparison.

---

# Part 3 – Quantum Machine Learning Model and Local Adaptation

## 1. Overview

This part of the project focused on developing and evaluating an 8-qubit Variational Quantum Classifier (VQC) for diabetic retinopathy grading.

The main research question was:

**With a matched parameter budget, can an 8-qubit quantum classification head adapt to a new clinic or population using fewer local ophthalmologist labels than comparable classical heads?**

The quantum model was compared against four classical classification models using the same eight learned image features.

The primary evaluation metric was AUC for referable diabetic retinopathy:

- Grades 0–1: Non-referable DR
- Grades 2–4: Referable DR

## 2. Quantum Feature-Map Experiments

Three quantum feature maps were evaluated.

| Feature Map | Qubits | Trainable Parameters | Validation AUC |
|---|---:|---:|---:|
| Ry Angle Encoding | 8 | 32 | 0.9339 |
| ZZ Encoding | 8 | 32 | 0.8731 |
| Amplitude Encoding | 3 | 30 | 0.8446 |

**Result:** Ry angle encoding achieved the highest validation AUC and was selected for the final quantum model.

## 3. Final Quantum Model Architecture

The final Variational Quantum Classifier used the following architecture:

- 8 qubits, with one input feature encoded per qubit.
- Ry angle encoding for input features.
- Two trainable variational layers.
- Trainable Ry and Rz rotations on all eight qubits.
- Linear CNOT entanglement chain.
- 32 trainable parameters.
- Global readout using the average Pauli-Z expectation across all eight qubits, converted into a probability.

### Training Configuration

| Setting | Configuration |
|---|---|
| Framework | PennyLane |
| Simulator | lightning.qubit |
| Differentiation | Adjoint differentiation |
| Optimizer | Adam |
| Learning Rate | 0.01 |
| Batch Size | 16 |
| Epochs | 5 |
| Best Validation AUC | 0.939369 |
| Best Epoch | 2 |

The best public validation checkpoint was used for public testing and as the starting point for each local quantum adaptation experiment.

## 4. Quantum Feature Scaling

For quantum angle encoding, the eight learned features were scaled using MinMaxScaler.

- The scaler was fitted only on the public training dataset.
- The feature range was set to `[0, π]`.
- The same fitted scaler was reused for validation, public testing, and local clinical data.
- No new scaler was fitted using local data.

This maintained consistent feature scaling across the public and local datasets.

## 5. Public Dataset Results

The final quantum model was evaluated on the untouched MMRDR-CFP public test set.

| Model | Public Test AUC |
|---|---:|
| Logistic Regression | 0.9300 |
| RBF-SVM | 0.9280 |
| Matched MLP (31 Parameters) | 0.9350 |
| Fourier Logistic Regression | 0.9340 |
| Ry Variational Quantum Classifier | 0.9332 |

The Ry VQC achieved competitive performance compared with the classical models. However, it did not outperform the matched MLP or Fourier Logistic Regression on the public test set.

The main investigation therefore focused on local low-label adaptation.

## 6. Local Clinical Dataset

The quantum experiments used a cleaned local clinical cohort.

After duplicate cleanup:

- 253 unique retinal images were identified.
- 252 images had usable ophthalmologist grades.
- One image was excluded because its grade was missing.

### Grade Distribution

| DR Grade | Number of Images |
|---|---:|
| Grade 0 | 113 |
| Grade 1 | 59 |
| Grade 2 | 39 |
| Grade 3 | 18 |
| Grade 4 | 23 |
| **Total** | **252** |

### Binary Class Distribution

| Category | Images |
|---|---:|
| Non-referable DR | 172 |
| Referable DR | 80 |
| **Total** | **252** |

**Dataset count clarification:** Part 2 used 253 valid labelled images for its classical external validation workflow. The quantum experiments used 252 usable labelled images after excluding one additional image with a missing grade. Therefore, the two experimental workflows do not have identical local dataset sizes.

## 7. P4 Shared-Split Local Low-Label Adaptation Protocol

The P4 experiment evaluated three local ophthalmologist label budgets:

- 25 labels
- 50 labels
- 100 labels

The cleaned local feature file was `local_8_features_labeled.csv`. It contained 252 labelled images: 172 non-referable and 80 referable.

The authoritative split file was `local_adaptation_splits.csv`. The existing split assignments were loaded and validated rather than regenerated.

For each label budget:

- 20 stratified draws were performed.
- The remaining labelled local images in each draw were used for held-out evaluation.
- The exact same adaptation and evaluation assignments were used for every classical model and the VQC.
- The VQC started each adaptation draw from the same best public Ry checkpoint.
- The public feature scaler was reused for local quantum inputs.
- No new local feature scaler was fitted.

The resulting evaluation set sizes were:

| Adaptation Labels | Evaluation Images |
|---|---:|
| 25 | 227 |
| 50 | 202 |
| 100 | 152 |

The notebook validates expected split keys, duplicate IDs, disjoint adaptation/evaluation IDs, complete coverage of all 252 labelled images, and the presence of both classes in each evaluation set.

The held-out local AUC for referable diabetic retinopathy was the primary endpoint.

## 8. P4 Local Adaptation Results

The following table presents the mean local AUC for each model across the three label budgets using the authoritative P4 shared splits. The classical results in this table are from the updated classical-baselines notebook; the VQC results are from the quantum workflow.

| Model | 25 Labels | 50 Labels | 100 Labels |
|---|---:|---:|---:|
| Logistic Regression | 0.9093 | 0.9064 | 0.9146 |
| RBF-SVM | 0.8981 | 0.9027 | 0.8992 |
| Matched MLP | 0.8708 | 0.8999 | 0.9205 |
| Fourier Logistic Regression | 0.8937 | 0.9044 | 0.9175 |
| **Ry VQC** | **0.9252** | **0.9266** | **0.9224** |

The Ry VQC achieved the highest mean local AUC at all three label budgets in this experimental workflow.

Its strongest relative performance was observed when only 25 or 50 local ophthalmologist labels were available.

**Comparison note:** The classical results in this section belong to the quantum experiment's own paired comparison. They are different from the Part 2 classical adaptation results and should not be mixed with the Part 2 or integration tables.

## 9. Paired Delta AUC and Statistical Analysis

To evaluate the difference between the quantum and classical models on the same P4 draws, paired Delta AUC was calculated:

**Delta AUC = AUC_quantum − AUC_classical**

A 95% bootstrap confidence interval was calculated from the 20 paired adaptation-draw differences, using 10,000 bootstrap resamples and random seed 42.

The decision rule was that a quantum advantage was considered statistically supported only when the entire 95% confidence interval was above zero.

### Results

| Labels | Classical Baseline | Delta AUC | 95% Confidence Interval | Supported? |
|---|---|---:|---|---|
| 25 | Logistic Regression | +0.0159 | [0.0102, 0.0222] | Yes |
| 25 | RBF-SVM | +0.0271 | [0.0190, 0.0369] | Yes |
| 25 | Matched MLP | +0.0543 | [0.0233, 0.0973] | Yes |
| 25 | Fourier Logistic | +0.0314 | [0.0176, 0.0494] | Yes |
| 50 | Logistic Regression | +0.0203 | [0.0141, 0.0275] | Yes |
| 50 | RBF-SVM | +0.0239 | [0.0178, 0.0301] | Yes |
| 50 | Matched MLP | +0.0267 | [0.0157, 0.0409] | Yes |
| 50 | Fourier Logistic | +0.0222 | [0.0157, 0.0288] | Yes |
| 100 | Logistic Regression | +0.0079 | [0.0029, 0.0135] | Yes |
| 100 | RBF-SVM | +0.0233 | [0.0171, 0.0306] | Yes |
| 100 | Matched MLP | +0.0020 | [-0.0008, 0.0047] | No |
| 100 | Fourier Logistic | +0.0049 | [-0.0007, 0.0108] | No |

### Statistical Interpretation

- At 25 labels, the quantum model showed a statistically supported advantage over all four classical baselines.
- At 50 labels, the quantum model also showed a statistically supported advantage over all four classical baselines.
- At 100 labels, the advantage remained supported against Logistic Regression and RBF-SVM.
- At 100 labels, the confidence intervals against the Matched MLP and Fourier Logistic Regression included zero. Therefore, the advantage was not statistically supported against these two models.

These statistical findings apply to the paired experiments reported in the quantum notebook. They do not establish statistical significance for the separate Part 2 integration comparison.

## P4 – Classical vs. Quantum Model Comparison

The following table compares the mean AUC of four classical machine-learning models against the 8-qubit Variational Quantum Classifier (VQC) across three local adaptation budgets. All models use the same 20 shared adaptation/evaluation splits.

| Model Type | Model | 25 Labels (Mean AUC) | 50 Labels (Mean AUC) | 100 Labels (Mean AUC) |
|---|---|---:|---:|---:|
| Classical | Logistic Regression | 0.909292 | 0.906352 | 0.914573 |
| Classical | RBF-SVM | 0.898091 | 0.902712 | 0.899169 |
| Classical | Matched MLP (31 Parameters) | 0.870842 | 0.899932 | 0.920478 |
| Classical | Fourier Logistic Regression | 0.893737 | 0.904427 | 0.917498 |
| **Quantum** | **Ry Variational Quantum Classifier (32 Parameters)** | **0.925166** | **0.926625** | **0.922446** |

### Key Observations

- **25 labels:** VQC achieved the highest mean AUC (0.925166), outperforming all four classical baselines.
- **50 labels:** VQC again achieved the highest mean AUC (0.926625).
- **100 labels:** VQC achieved the highest mean AUC (0.922446), although its advantage over the Matched MLP and Fourier Logistic Regression was not statistically established.
- The VQC showed its clearest advantage in the low-label adaptation settings (25 and 50 labels).

**Evaluation Metric:** Area Under the ROC Curve (AUC).

**Experimental Protocol:** 20 paired stratified draws per adaptation budget, with identical splits across all five models.

## 10. Main Findings

The results indicate that the Ry VQC performed particularly well in the low-label local adaptation setting.

The quantum model achieved the highest mean local AUC at 25, 50, and 100 labels in its own experimental comparison. Statistical analysis supported its advantage over all four classical baselines at 25 and 50 labels.

However, when 100 local labels were available, the quantum advantage was no longer statistically supported against the strongest classical baselines: the Matched MLP and Fourier Logistic Regression.

The findings do not establish that quantum models are always better than classical models. Instead, they suggest that the VQC may provide its clearest benefit when adapting to a new clinical population with a limited number of labelled examples.

## 11. Limitations

The experiments had several limitations:

- The local clinical cohort contained only 252 usable labelled images in the quantum experiments.
- Local adaptation was evaluated using one clinical cohort.
- The final quantum experiments were primarily simulation-based.
- The quantum advantage was strongest in the low-label setting.
- At 100 labels, the advantage was not statistically supported against all strong classical baselines.
- The historical P2 classical workflow and the P4 shared-split workflow use different local dataset sizes, evaluation splits, and adaptation procedures. P2 and P4 results must therefore remain separate.
- Additional clinical populations are required before making broader conclusions.

## 12. Future Work

Potential future improvements include:

1. Repeating the same low-label adaptation protocol on additional retinal datasets and clinical populations.
2. Evaluating the final corrected global-readout VQC under finite-shot conditions.
3. Testing the final VQC on real quantum hardware to investigate its robustness under realistic quantum noise.

## 13. Completed Deliverables

The quantum contribution included:

- Final Colab notebook containing the quantum experiments and local adaptation analysis.
- Quantum feature-map ablation results.
- Final public test results.
- Local adaptation AUC summary and model comparison tables.
- Paired Delta AUC comparisons.
- 95% bootstrap confidence intervals.
- Local adaptation AUC figures.
- Delta AUC confidence-interval figures for 25, 50, and 100 labels.

The notebook was pushed to the shared project repository and the partner's repository.

## 14. Partner Contribution Summary

The quantum contribution implemented an 8-qubit Variational Quantum Classifier using Ry angle encoding and compared its performance with classical classification heads.

The experiments evaluated public dataset performance and adaptation to a local clinical cohort using 25, 50, and 100 ophthalmologist labels.

The results showed that the quantum classifier achieved its clearest statistically supported advantage in the low-label adaptation setting.

---

# Project Files and Outputs

The project generated feature arrays, trained model checkpoints, dataset splits, evaluation results, adaptation results, comparison tables, and visualizations.

## Output Directories

- `FEATURES/` – Extracted feature representations.
- `RESULTS/` – Model evaluation metrics, prediction results, and experimental outputs.
- `SPLITS/` – Dataset split information and related CSV files.

## Main Notebooks

| Notebook | Purpose |
|---|---|
| `model_training_and_results_p1_p2_11k_imges.ipynb` | MMRDR-CFP preparation, ResNet18 training, feature extraction and classical baseline experiments |
| `P2_DFPD_External_Validation_Classical_Baselines_256_images.ipynb` | Preserves P2 DFPD annotation processing, B1–B4 external validation and historical P2 adaptation; also contains the P4 classical local adaptation experiments |
| `P4_QML_Project.ipynb` | Quantum feature-map experiments, VQC training, public testing and local quantum adaptation |
| `P5_Quantum_Classical_Integration_and_Final_Analysis.ipynb` | P4 shared-split quantum-classical integration, paired comparisons, and final AUC visualization |

## Final Project Summary

The project established a complete workflow for diabetic retinopathy classification using public retinal images and external clinical data.

Part 1 developed the ResNet18 image-processing and feature-extraction pipeline. Part 2 implemented classical machine-learning baselines and evaluated their performance on the public and external datasets. Part 3 developed an 8-qubit Variational Quantum Classifier and investigated its performance under limited local-label adaptation.

The quantum experiments reported a statistically supported advantage in the low-label setting against their paired classical baselines. However, the separate integration comparison was descriptive and did not establish definitive quantum superiority.

Overall, the project provides an experimental investigation of classical and quantum machine-learning approaches for diabetic retinopathy classification under domain shift.
