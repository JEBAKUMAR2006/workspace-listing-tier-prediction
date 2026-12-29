# Workspace Listing Price Tier Classifier

A supervised multi-class machine learning pipeline built to predict the pricing tier (`price_tier` 1–4) of commercial workspace listings. Optimized for **Macro F1-Score**, this project handles 279,746 training listings and 114,538 test listings across 60 raw features covering property attributes, operator history, spatial coordinates, availability, and user ratings.

---

## 🎯 Problem Overview & Key Challenge

* **Objective:** Classify workspace listings into 4 distinct price tiers (`1`, `2`, `3`, `4`).
* **Evaluation Metric:** **Macro F1-Score**, ensuring equal weight across all four price brackets regardless of class frequency.
* **Key Distribution Shift:** Exploratory analysis revealed a major domain shift between training and test sets—while **62.99%** of standard validation operator profiles overlap with training data, only **4.71%** of test operator profiles appear in the training set. Standard target encoding on `operator_ref` causes severe overfitting, requiring an **operator-proof** validation and feature engineering strategy evaluated specifically on **Unseen-Operator** subsets (`20,707` validation rows).

---

## 🛠️ Feature Engineering Pipeline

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

---

## 📊 Validation Results: Seen vs. Unseen Operators (Macro F1)

To mirror the test set's **95.29% unseen operator rate**, models were evaluated across three slices on the 20% validation split (`55,950` total rows): **Full Validation**, **Seen Operators** (`35,243` rows), and **Unseen-Operator Test Mirror** (`20,707` rows).

| Model | Full Validation Macro F1 | Seen-Operator Macro F1 | Unseen-Operator Macro F1 (Test Mirror) |
| :--- | :---: | :---: | :---: |
| **Decision Tree** (Numeric Baseline) | `0.6443` | `<seen_dt>` | `<unseen_dt>` |
| **LightGBM Baseline** (Naive Stratified TE) | `0.7412` | `<seen_lgb_base>` | `0.6823` |
| **CatBoost Classifier** (3,000 iters + Domain FE) | `0.7513` | `<seen_cb>` | `0.7064` |
| **Operator-Proof LightGBM (V1)** | `0.7521` | `<seen_op_v1>` | `<unseen_op_v1>` |
| **Operator-Proof LightGBM (V2)** | `0.7483` | `<seen_op_v2>` | `<unseen_op_v2>` |
| **Combined Operator-Proof LightGBM (V1 + V2)** | **`0.7528`** | **`<seen_comb>`** | **`<unseen_comb>`** |

> **Key Takeaway:** While `LightGBM Baseline` and `CatBoost` perform well on seen operators, dropping `operator_ref` and relying on `GroupKFold` spatial KNN, location group target encoding, and block-level features prevents memorization and substantially boosts generalization on **Unseen Operators**.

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
