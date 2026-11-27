# Model Card: ResNet-18 MILK10k 11-Class Classifier

## 1. Model Details
- **Developer:** EADA Computer Vision Student
- **Architecture:** Pretrained ResNet-18 with retrained 11-class classification head [2, 15]
- **Input:** Single dermoscopic image (224×224 RGB, ImageNet normalized) [16, 22, 24]
- **Output:** 11-class probability distribution over ISIC lesion categories [16, 23]
- **License:** CC-BY-NC 4.0 [25]

## 2. Intended Use & Clinical Framing
- **Primary Use:** Decision support and triage aid for primary care clinicians and general dermatologists [26].
- **Out of Scope:** Standalone diagnostic tool or replacement for histopathological biopsy [26].
- **Target Population:** Patients presenting with suspicious pigmented/non-pigmented skin lesions flagged for clinical evaluation [26, 27].

## 3. Training & Validation Data
- **Dataset:** MILK10k Benchmark (10,480 images, 5,240 unique lesions) [20, 28].
- **Split Scheme:** Leak-free `StratifiedGroupKFold` on `lesion_id` (70% train, 15% validation, 15% test) [2, 11, 12].
- **Data Bias:** Biopsy-enriched dataset (95.7% histopathology confirmed; 69.3% malignant prevalence) [29, 30]. Accuracy on this dataset does not reflect real-world clinic prevalence [29, 30].

## 4. Performance Metrics
- **Primary Metric:** Macro-averaged F1 Score [2, 10, 31].
- **Validation Macro-F1 (11-Class):** 0.642 [2].
- **3-Class Benchmark (ResNet-18):** Val Macro-F1 = 0.660 | Test Macro-F1 = 0.627 [32].

## 5. Fairness & Subgroup Analysis
- **Skin Tone (Fitzpatrick):** Evaluated per `skin_tone_class`; performance is lower on under-represented darker skin tones (Types V–VI) due to sample sparsity in MILK10k [10, 33].
- **Sex:** Consistent Macro-F1 between male and female cohorts [10].

## 6. Caveats & Limitations
1. Handcrafted or deep features mix hair, bubbles, and surrounding normal skin [34].
2. Class imbalance severely affects rare classes (`DF`, `INF`, `MAL_OTH`) [31, 35].