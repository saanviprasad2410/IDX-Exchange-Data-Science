# IDX Exchange — California Home Price Prediction

**Author:** Saanvi Prasad · IDX Exchange Data Science Internship (Fall 2026)

Predicting the final sale price (`ClosePrice`) of single-family homes in California from CRMLS sold-listing data, and serving the model in a simple Streamlit app.

**Best result:** a tuned **LightGBM** model predicts April 2026 sale prices with **R² = 0.898** and a typical error (**MdAPE**) of **7.8%** (top/bottom 0.5% of prices excluded). 85% of homes are predicted within 20% of their real price.

---

## 1. Dataset

| | |
| --- | --- |
| **Source** | CRMLS (California Regional MLS) monthly **sold** files, provided by IDX Exchange: `CRMLSSold202502.csv` … `CRMLSSold202604.csv` (15 months, Feb 2025 – Apr 2026) |
| **Extra data** | California school district boundaries, 2024–25 (`DistrictAreas2425.shp`, California Department of Education) |
| **Filter** | `PropertyType = "Residential"` and `PropertySubType = "SingleFamilyResidence"`, duplicates removed by `ListingKey` |
| **Size** | 324,496 raw rows → 162,454 single-family sales → **162,091** after cleaning |
| **Target** | `ClosePrice` (modeled as log price) |
| **Train / test** | Train = **Mar 2025 – Mar 2026** (140,798 sales) · Test = **Apr 2026** (12,465 sales) |

> The raw CSV files are **not included** in this repository because they are licensed MLS data. To re-run the code, place the files in your own data folder (see [Section 6](#6-how-to-re-run-the-code)).

---

## 2. Preprocessing (`02_preprocessing.ipynb`)

1. **Removed rows that aren't real sales** (363 rows, 0.2%):
   - close price under $10,000
   - living area outside 300–20,000 sq ft
   - price per sq ft outside $50–$5,000
   - close price more than 3× off the list price
2. **Fixed impossible values** by setting them to missing: 0 or 20+ bedrooms/bathrooms, lots over 100 acres, year built before 1850, coordinates outside California.
3. **Missing values:** filled with the **training-set median**, plus 0/1 `_missing` flags for the columns with the most gaps. Missing yes/no fields count as 0.
4. **Log transform** of price, living area and lot size, because they are right-skewed.
5. **Encoding:** one-hot encoded county and city. Cities with fewer than 100 training sales are grouped as "Other".
6. **Normalizing:** standardized the number columns using the training mean and standard deviation.
7. **Time-based split:** the most recent month is the test set. The number of training months (**X = 13**) was chosen using March 2026 as a validation month, so the test month was never used for tuning.

All filling, encoding and scaling values are learned from the training data only, to avoid leakage.

**Feature engineering (Week 6, `04_model_comparison_updated.ipynb`):**
- `BedBathRatio` (bedrooms ÷ bathrooms) and `AgeAtSale` (sale year − year built)
- **School district:** each home matched to its 2024–25 school district with a GeoPandas spatial join
- `DistrictPriceLevel`: each district's typical log price per sq ft, from **training sales only**, blended toward the statewide median for small districts. This became the **most important feature**.

**Outliers (Weeks 7–8):** the final results exclude the top and bottom 0.5% of prices (under $195,000 or over $8,300,450, cutoffs from the training data). This removes 127 of 12,465 April homes.

---

## 3. Models tested

| Week | Notebook | Model | Test R² (all April homes) |
| --- | --- | --- | --- |
| 4 | `03_baseline_model.ipynb` | Linear Regression, 4 size features only | 0.433 |
| 4 | `03_baseline_model.ipynb` | **Baseline:** Linear Regression, all features, log price | 0.676 |
| 5 | `04_model_comparison.ipynb` | Decision Tree (depth tuned on March) | 0.746 |
| 5 | `04_model_comparison.ipynb` | Random Forest (100 trees) | 0.742 |
| 6 | `04_model_comparison_updated.ipynb` | Random Forest + engineered features + school district | 0.762 |
| 7 | `05_advanced_models.ipynb` | **LightGBM (gradient boosting), tuned** | **0.803** |

**LightGBM tuning (Week 7):** tested `max_depth` 4, 6, 8 × `learning_rate` 0.05, 0.1 on the March 2026 validation month. `n_estimators` was picked from the validation error curve. **Best: max_depth = 6, learning_rate = 0.05, n_estimators = 5,000.**

---

## 4. Best results (`06_evaluation.ipynb`, saved in `metrics_summary.csv`)

April 2026 test set, top/bottom 0.5% of prices excluded (12,338 homes):

| Model | R² | MAE | MAPE | **MdAPE** | Within 10% | Within 20% |
| --- | --- | --- | --- | --- | --- | --- |
| Linear Regression | 0.804 | $219K | 16.2% | 11.3% | 45% | 73% |
| Random Forest | 0.860 | $175K | 12.5% | 8.1% | 57% | 82% |
| **LightGBM (best)** | **0.898** | **$155K** | **11.3%** | **7.8%** | **60%** | **85%** |

With **all** April homes kept, LightGBM scores R² = 0.803 with the same 7.8% MdAPE. A few very expensive homes pull the dollar R² down, but the typical percent error barely changes.

**MAPE** is the average percent error; **MdAPE** is the median, or typical, percent error.

### Key findings
- **Location is the biggest factor.** The school district price level is about 45% of LightGBM's feature importance, followed by living area.
- **Mid-priced homes are predicted best.** MdAPE is about 6% for $500K–$1M homes and rises to about 14% for $3M+ homes.
- **Expensive homes are under-predicted.** For $3M+ homes, the model guesses about 10% too low.
- **County:** most accurate in Riverside and San Bernardino (about 6.5% MdAPE), least accurate in Monterey, San Mateo and Alameda (10–11%).
- **Home type:** newer and mid-sized homes (1,000–3,000 sq ft) are easiest to predict. Homes over 75 years old and over 4,000 sq ft are hardest.
- **MAPE > MdAPE:** about 1.6% of homes miss by more than 50%, mostly cheap homes predicted far too high (likely fixer-uppers or unusual sales).

---

## 5. Prediction app (`app.py`)

A Streamlit app: enter **living area, bedrooms, bathrooms and lot size** (plus **county and city**) and get a predicted price with a typical range.

- `07_app_model.ipynb` trains a LightGBM model on just these inputs and saves it with **joblib** as `app_model.joblib`. The saved bundle holds the model, its column list, the city groups and the test MdAPE.
- `app.py` loads that file once, prepares the user's inputs the same way as the training data (one-hot location, "Other" cities, log price), and shows the price ± the MdAPE.
- **Why county and city:** with only the 4 house inputs, the typical error was about 29%. Adding county and city brought it to about **11%** (R² ≈ 0.80).

---

## 6. How to re-run the code

### Requirements
- Python 3.10 or newer
- Install the libraries:
  ```
  pip install -r requirements.txt
  ```

### Data setup
1. Put these files in **one folder**:
   - the 15 files `CRMLSSold202502.csv` … `CRMLSSold202604.csv`
   - the school district shapefile files `DistrictAreas2425.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`
2. At the top of **each notebook**, change the `path` variable to that folder:
   ```python
   path = r"C:\Users\<you>\Desktop\idxexchange"
   ```

### Run the notebooks in order

| Order | Notebook | What it does | Creates |
| --- | --- | --- | --- |
| 1 | `01_exploration.ipynb` | Week 1–2: loads the data, EDA, distributions, missing values | — |
| 2 | `02_preprocessing.ipynb` | Week 3: cleaning, choosing X, train/test split | `cleaned_data.csv`, `train_data.csv`, `test_data.csv` |
| 3 | `03_baseline_model.ipynb` | Week 4: Linear Regression baseline | `baseline_results.csv` |
| 4 | `04_model_comparison.ipynb` | Week 5: Decision Tree and Random Forest | `model_comparison_results.csv` |
| 5 | `04_model_comparison_updated.ipynb` | Week 6: feature engineering + school districts | `feature_engineering_results.csv` |
| 6 | `05_advanced_models.ipynb` | Week 7: LightGBM + tuning (a few minutes) | `advanced_model_results.csv`, `lightgbm_tuning.csv` |
| 7 | `06_evaluation.ipynb` | Week 8: MAPE, MdAPE, price bands, counties | `metrics_summary.csv`, `price_band_metrics.csv` |
| 8 | `07_app_model.ipynb` | Week 9: trains and saves the app model | `app_model.joblib` |

Notebooks 03 onward only need `train_data.csv` and `test_data.csv` (and the shapefile for 04–06), so after running 02 once, each later notebook can be run on its own.

> LightGBM can give very slightly different numbers on different computers (usually in the 3rd decimal).

---

## 7. How to launch the app

1. Make sure `app.py` and `app_model.joblib` are in the **same folder**. If `app_model.joblib` is missing, run `07_app_model.ipynb` first.
2. In a terminal, go to that folder and run:
   ```
   python -m streamlit run app.py
   ```
3. A browser tab opens at `http://localhost:8501`. Enter the home's details and click **Predict price**.
4. To stop the app, press **Ctrl + C** in the terminal.

---

## 8. Limitations

- Tested on **one month** (April 2026). Results could differ in other months or market conditions.
- The model doesn't know a home's **condition, views, upgrades or exact neighborhood**, which matters most for expensive and older homes.
- Unusual sales (fixer-uppers, family sales) cause the largest misses.
- The app model uses fewer inputs than the full model, so it is less accurate (about 11% vs. 7.8% typical error).

---

## 9. Repository structure

```
├── 01_exploration.ipynb              # Weeks 1–2: data exploration
├── 02_preprocessing.ipynb            # Week 3: cleaning + train/test split
├── 03_baseline_model.ipynb           # Week 4: Linear Regression baseline
├── 04_model_comparison.ipynb         # Week 5: Decision Tree + Random Forest
├── 04_model_comparison_updated.ipynb # Week 6: feature engineering + school districts
├── 05_advanced_models.ipynb          # Week 7: LightGBM + tuning
├── 06_evaluation.ipynb               # Week 8: MAPE, MdAPE, price bands
├── 07_app_model.ipynb                # Week 9: trains + saves the app model
├── app.py                            # Week 9: Streamlit app
├── app_model.joblib                  # saved app model
├── metrics_summary.csv               # Week 8: final metrics
├── requirements.txt                  # Python libraries
└── README.md                         # this file
```
