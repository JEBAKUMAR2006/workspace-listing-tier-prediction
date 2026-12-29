# Workspace Listing Price Tier Classifier

A supervised multi-class machine learning pipeline built to predict the pricing tier (`price_tier` 1–4) of commercial workspace listings. Optimized for **Macro F1-Score**, this project handles 279,746 training listings and 114,538 test listings across 60 raw features covering property attributes, operator history, spatial coordinates, availability, and user ratings.

---

## 🎯 Problem Overview & Key Challenge

* **Objective:** Classify workspace listings into 4 distinct price tiers (`1`, `2`, `3`, `4`).
* **Evaluation Metric:** **Macro F1-Score**, ensuring equal weight across all four price brackets regardless of class frequency.
* **Key Distribution Shift:** Exploratory analysis revealed a major domain shift between training and test sets—while **62.99%** of standard validation operator profiles overlap with training data, only **4.71%** of test operator profiles appear in the training set. Standard target encoding on `operator_ref` causes severe overfitting, requiring an **operator-proof** validation and feature engineering strategy evaluated specifically on **Unseen-Operator** subsets (`20,707` validation rows).

---

## 🛠️ Feature Engineering & Modeling Pipeline

1. **Spatial & Coordinate Correction:**
   * Fixed swapped `geo_lat` and `geo_lon` values across 13 of the 16 metropolitan markets.
   * Computed Euclidean distances to metro/zone centroids, 45-degree rotated coordinates, and relative capacity ratios (`max_seats`, `workstations`, `facility_count`) against zone and metro averages.
   * Built street-block contextual features using **cKDTree** spatial nearest neighbors (`k=15`, `k=40`) excluding same-operator listings.

2. **Outlier & Rental Term Cleaning:**
   * Masked extreme sentinel values (`> 1,000,000`) in `max_term_days`, `max_term_floor`, `max_term_ceiling`, and `max_term_avg` with missingness indicators.
   * Engineered booking term ratios and floor-to-ceiling ranges.

3. **Operator Portfolio & Tenure:**
   * Created heuristic operator fingerprints (`operator_ref` + platform age + active duration) to compute target-free portfolio statistics (listing counts, mean/std of seats, zones, and ratings) without leaking `operator_ref` labels.

4. **Temporal, Availability & Rating Dynamics:**
   * Extracted snapshot duration, remaining calendar days, and review recency/growth ratios (`review_count_12m` vs. `review_count_prev_yr`).
   * Calculated occupancy rates across 30-, 60-, 90-, and 365-day look-ahead windows (`open_slots_a` through `open_slots_e`).
   * Engineered rating dispersion metrics (`score_mean`, `score_std`, `score_range`) and perceived value gaps (`score_overall - score_value`).
   * Multi-hot encoded the `facilities` list and extracted out-of-fold linear facility tier probabilities via `GroupKFold` Logistic Regression.

5. **Regime-Aware Ensembling:**
   * Combined **Operator-Proof LightGBM (V1 & V2)** with **CatBoost** using a **3-regime tuned routing strategy** (Exact Seen Operator, Familiar Operator, and Unseen Operator regimes) alongside post-processing threshold/prior tuning for Macro F1.

---

## 📊 Validation Results: Full Validation vs. Unseen-Operator Mirror (Macro F1)

To mirror the test set's **95.29% unseen operator rate**, all models were benchmarked on both the **Full Validation Set** (`55,950` rows) and the **Unseen-Operator Mirror** (`20,707` rows):

| Model | Full Validation Macro F1 | Unseen-Operator Mirror Macro F1 |
| :--- | :---: | :---: |
| **Decision Tree** (Numeric Baseline) | `0.6443` | `0.6230` |
| **LightGBM Baseline** (Naive Stratified TE) | `0.7412` | `0.6823` |
| **CatBoost (3000 iter)** | `0.7513` | `0.7064` |
| **LightGBM Operator-Proof V1** | `0.7520` | `0.7088` |
| **LightGBM Operator-Proof V2** | `0.7483` | `0.7090` |
| **LightGBM Combined V1 + V2** | `0.7528` | `0.7120` |
| **Ensemble (raw routing)** | **`0.7604`** | `0.7146` |
| **Ensemble (3-regime, tuned)** | `0.7584` | **`0.7168`** |

> **Key Takeaway:** Replacing naive target encoding with operator-proof `GroupKFold` features boosted Unseen-Operator Macro F1 from `0.6823` to `0.7120` (+0.0297), and **3-regime tuned ensembling** pushed generalization on unseen operators to **`0.7168`**.

---

## 📁 Repository Structure

```text
├── notebooks/
│   └── workspace-price-tier-classifier.ipynb   # Full EDA, feature engineering & modeling notebook
├── README.md
└── requirements.txt
```

---

## 🚀 Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn lightgbm catboost scipy
   ```

3. **Run the notebook:**
   * Place `train.csv` and `test.csv` in your working data directory and update `train_path` / `test_path`.
   * Set `RETRAIN_MODELS = True` in the LightGBM/CatBoost sections to train models from scratch, or load precomputed out-of-fold probability arrays (`.npy`) for fast evaluation.
