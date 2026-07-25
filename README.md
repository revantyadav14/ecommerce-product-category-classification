# E-commerce Product Category Classification

Multi-class text classification of e-commerce product listings into product categories, using TF-IDF features with classical ML, benchmarked against a fine-tuned DistilBERT transformer.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Approach & EDA Highlights](#approach--eda-highlights)
- [Key Findings](#key-findings)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [How to Run](#how-to-run)

---

## Problem Statement

E-commerce platforms rely on accurate product categorization for search relevance, catalog navigation, and recommendation systems. When sellers self-report categories, or upload listings in bulk, miscategorization is common, and manual review does not scale with catalog size.

This project builds a text-based product classifier that predicts a listing's category (Household, Books, Electronics, or Clothing & Accessories) from its title and description alone, with a focus on comparing classical machine learning against transformer-based fine-tuning, and understanding whether the added complexity of a transformer is actually justified for this task.



## Dataset

[E-commerce Text Classification Dataset](https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification), sourced from Kaggle (originally scraped from Indian e-commerce platforms).

The dataset contains 50,425 product listings, each with a category label and a text field (title and description combined). It has 4 categories: Household, Books, Electronics, and Clothing & Accessories.

The raw data required substantial cleaning before use. It contained 1 missing text value, and a large proportion of duplicate listings, later found to represent the same product re-listed by multiple sellers or editions, reusing identical publisher/manufacturer description text. This is discussed further in [Approach & EDA Highlights](#approach--eda-highlights).

| Field | Description |
|---|---|
| category (target) | Product category: Household, Books, Electronics, or Clothing & Accessories |
| text | Product title and description, combined |


## Approach & EDA Highlights

**1. Exploratory Data Analysis**

Before any cleaning or modeling, the raw dataset was examined for class balance, text characteristics, and data quality issues.

**Class Distribution**

![Class Distribution](outputs/class_distribution.png)
*The dataset shows mild class imbalance: Household (38.3%) is the largest category, Clothing & Accessories (17.2%) the smallest. This was handled through evaluation metric choice (macro-F1) rather than resampling.*

**Text Length**

![Word Count by Category](outputs/word_count_by_category.png)
*Word count is right-skewed across all categories (median 78 words, mean 114, driven up by a small number of very long listings). Electronics has the longest median description length (spec-heavy), Clothing & Accessories has the shortest.*

**Duplicate Detection**

Manual inspection of sample listings revealed a large proportion of exact and near-duplicate text. Investigation traced this to real marketplace behavior; the same product (for example, a specific book or printer cartridge) is frequently re-listed by multiple sellers or editions, each reusing identical publisher or manufacturer description text. This was confirmed as genuine since duplicate groups showed zero conflicting category labels.

![Class Proportions Before and After Deduplication](outputs/proportions_before_after_dedup.png)
*Deduplication (on cleaned, normalized text) removed 45.1% of rows. Class proportions shifted slightly after deduplication, Electronics decreased and Clothing & Accessories increased, indicating Electronics listings had relatively higher duplication.*

**2. Preprocessing**

Text was cleaned for classical ML use: CSS/HTML artifact removal, encoding artifact correction, lowercasing, punctuation removal, whitespace normalization, and English stopword removal (NLTK). Deduplication was performed on cleaned text, not raw text, since near-duplicate listings (differing only in casing or punctuation) would otherwise be missed. This ordering was corrected mid-project after an initial version, deduplicating on raw text, was found to allow train/validation/test leakage; see [Key Findings](#key-findings).

Data was split 60/20/20 into train, validation, and test sets, stratified by category, with the split performed after deduplication to guarantee no shared text across sets.

**3. Feature Engineering**

TF-IDF vectorization (unigrams and bigrams, 10,000 max features) was fit on the training set only, then applied to validation and test sets, to avoid vocabulary leakage.

![Top TF-IDF Terms by Category](outputs/top_tfidf_terms.png)
*Top TF-IDF terms per category align clearly with intuitive category vocabulary confirming the feature representation captures meaningful category signal before any model was trained.*



## Key Findings

**1. Deduplication order caused leakage across splits.** 

An initial pipeline version deduplicated on raw text before cleaning, missing near-duplicate listings that differed only in casing or punctuation, which collapsed to identical strings once cleaned. This caused 15-18 rows of leakage between train and validation, and train and test, discovered during baseline model evaluation when validation accuracy looked unexpectedly strong. The pipeline was corrected to clean before deduplicating, and zero text overlap was confirmed across all three splits post-fix.

**2. KNN's failure was diagnosed.** 

KNN reached only 46.1% accuracy, collapsing to predicting "Books" for 75.7% of validation samples despite Books representing only 22.4% of the data. This was traced to the curse of dimensionality: with default Euclidean distance on 10,000-dimensional sparse TF-IDF vectors, points from other sparse, spread-out classes were frequently "nearest" to Books' unusually dense, distinct vocabulary cluster, even when they did not semantically belong there.

**3. Vocabulary overlap was a partial indicator of confusion.**

EDA-stage analysis of top TF-IDF terms per category flagged Electronics-Household and Clothing-Household as the pairs with the highest shared vocabulary. The confusion matrix confirmed Electronics-Household as the largest actual confusion pair, but Clothing-Household, despite equal predicted overlap, showed far fewer errors, showing that raw term overlap is a useful but incomplete predictor of confusion magnitude.

**4. Classical ML outperformed transformer fine-tuning, on both accuracy and efficiency.**

DistilBERT was fine-tuned on a stratified subset of training data and compared against SVM trained on the same subset for a fair, equal-data comparison. DistilBERT showed a modest edge, but required dramatically more training time than SVM, which itself outperformed DistilBERT outright when trained on the full training set. For this well-separated, moderate-vocabulary classification task, the added complexity and compute cost of transformer fine-tuning was not justified by the accuracy difference.



## Results

Six classical models were compared on the validation set, using macro-F1 as the primary metric to fairly represent performance across classes given the mild class imbalance.

| Model | Val Accuracy | Val Macro-F1 | Macro ROC-AUC | Train Time |
|---|---|---|---|---|
| Logistic Regression | 94.82% | 0.9475 | 0.9883 | 2.37s |
| Multinomial Naive Bayes | 93.55% | 0.9357 | 0.9844 | 0.09s |
| **Linear SVM** | **95.27%** | **0.9518** | **0.9904** | 1.60s |
| KNN | 46.09% | 0.4647 | 0.8020 | 0.05s |
| Decision Tree | 86.48% | 0.8642 | 0.9078 | 13.83s |
| Random Forest | 92.31% | 0.9228 | 0.9843 | 5.85s |

![Model Comparison](outputs/model_comparison_f1.png)
*Linear models and Naive Bayes lead clearly, consistent with TF-IDF's sparse, high-dimensional, linearly separable structure. Tree-based models trail, and KNN collapses entirely, a failure diagnosed in [Key Findings](#key-findings).*

Linear SVM was selected as the final classical model. Brief hyperparameter tuning (grid search on regularization strength) confirmed its default settings were already optimal, so it was carried forward untuned for simplicity and reproducibility.

**Confusion Matrix**

![Confusion Matrix](outputs/confusion_matrix_svm.png)
*Electronics-Household is the largest confusion pair, consistent with the vocabulary overlap identified during EDA. Books is the most cleanly separated category, with errors spread thinly across other classes rather than concentrated in one pair.*

**ROC Curves**

![ROC Curves](outputs/roc_curves_svm.png)
*All four classes achieve ROC-AUC above 0.98. Clothing & Accessories separates most cleanly and earliest, consistent with its highly distinctive vocabulary. Books and Electronics track closely despite differing confusion-matrix error counts, illustrating that ranking quality (AUC) and threshold-level error counts capture different aspects of performance.*

**Final Test Set Evaluation**

The test set was held out from all training, tuning, and model selection decisions, and used exactly once, on the final selected model.

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 95.27% | 95.07% |
| Macro-F1 | 0.9518 | 0.9511 |
| Macro ROC-AUC | 0.9904 | 0.9912 |

Test performance closely matches validation across all three metrics, confirming the model generalizes well to unseen data with no signs of overfitting or leakage.

**DistilBERT Comparison**

DistilBERT was fine-tuned as a secondary investigation into whether transformer-based methods offered a meaningful advantage over the classical approach. On an equal-sized training subset, DistilBERT scored 94.30% accuracy and 0.9421 macro-F1, against SVM's 93.59% and 0.9355 on the same subset, a modest gain that did not outweigh its substantially higher training cost. SVM trained on the full training set outperformed DistilBERT outright, and was retained as the final model. See [Key Findings](#key-findings) for the full reasoning.



## Repository Structure

```
ecommerce-text-detection/
├── Data/
│ ├── Raw/
│ └── Processed/ 
├── models/
├── notebooks/
│ ├── 01_eda.ipynb # Exploratory data analysis
│ ├── 02_cleaning.ipynb # Cleaning, deduplication, train/val/test split
│ ├── 03_text_preprocessing.ipynb # TF-IDF vectorization
│ ├── 04_modelling.ipynb # Baseline classical model training
│ ├── 05_evaluation.ipynb # Hyperparameter tuning, comparison, final evaluation
│ └── 06_DistilBERT.ipynb # Transformer fine-tuning and comparison
├── outputs/ # Exported plots used in this README
├── src/
│ └── preprocessing.py # Reusable text cleaning function
├── requirements.txt
└── README.md

```

Raw data is not included in this repository. See the [Dataset](#dataset) section for the download link.


## Tech Stack

**Language and Environment:** Python 3.13, VS Code, Jupyter Notebooks, virtual environment (venv)

**Data Handling:** pandas, numpy

**Visualization:** matplotlib

**NLP and Preprocessing:** NLTK (stopword removal), scikit-learn (TF-IDF vectorization)

**Modeling:** scikit-learn (Logistic Regression, Linear SVM, Multinomial Naive Bayes, KNN, Decision Tree, Random Forest), Hugging Face transformers and datasets (DistilBERT fine-tuning), PyTorch

**Model Persistence:** joblib



## How to Run

**1. Clone the repository and navigate into it**

```

git clone <repo-url>
cd ecommerce-text-detection
```

**2. Create and activate a virtual environment**

```
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```
pip install -r requirements.txt
```

**4. Download the dataset**

Download the CSV from the [dataset link](https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification), and place it in `Data/Raw/` as `ecommerceDataset.csv`.

**5. Run the notebooks in order**

```

notebooks/01_eda.ipynb
notebooks/02_cleaning.ipynb
notebooks/03_text_preprocessing.ipynb
notebooks/04_modelling.ipynb
notebooks/05_evaluation.ipynb
notebooks/06_DistilBERT.ipynb

```

Each notebook saves its outputs to `Data/Processed/` or `models/`, which the following notebook loads at the start. Note that `06_DistilBERT.ipynb` requires `torch`, `transformers`, and `datasets` (included in `requirements.txt`), and fine-tuning is CPU-feasible but slow; a GPU is recommended if available.