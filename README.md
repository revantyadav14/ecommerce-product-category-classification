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
*The dataset shows mild class imbalance: Household (38.3%) is the largest category, Clothing & Accessories (17.2%) the smallest, a ratio of roughly 2.2:1. This was judged mild enough to be handled through evaluation metric choice (macro-F1) rather than resampling.*

**Text Length**

![Word Count by Category](outputs/word_count_by_category.png)
*Word count is right-skewed across all categories (median 78 words, mean 114, driven up by a small number of very long listings). Electronics has the longest median description length (spec-heavy), Clothing & Accessories the shortest.*

**Duplicate Detection**

Manual inspection of sample listings revealed a large proportion of exact and near-duplicate text. Investigation traced this to real marketplace behavior: the same product (for example, a specific book or printer cartridge) is frequently re-listed by multiple sellers or editions, each reusing identical publisher or manufacturer description text. This was confirmed as genuine, non-synthetic scraped data rather than a data quality artifact, since duplicate groups showed zero conflicting category labels.

![Class Proportions Before and After Deduplication](outputs/proportions_before_after_dedup.png)
*Deduplication (on cleaned, normalized text) removed 45.1% of rows. Class proportions shifted slightly after deduplication, Electronics decreased and Clothing & Accessories increased, indicating Electronics listings had relatively higher duplication.*

**2. Preprocessing**

Text was cleaned for classical ML use: CSS/HTML artifact removal, encoding artifact correction, lowercasing, punctuation removal, whitespace normalization, and English stopword removal (NLTK). Deduplication was performed on cleaned text, not raw text, since near-duplicate listings (differing only in casing or punctuation) would otherwise be missed. This ordering was corrected mid-project after an initial version, deduplicating on raw text, was found to allow train/validation/test leakage; see [Key Findings](#key-findings).

Data was split 60/20/20 into train, validation, and test sets, stratified by category, with the split performed after deduplication to guarantee no shared text across sets.

**3. Feature Engineering**

TF-IDF vectorization (unigrams and bigrams, 10,000 max features) was fit on the training set only, then applied to validation and test sets, to avoid vocabulary leakage.

![Top TF-IDF Terms by Category](outputs/top_tfidf_terms.png)
*Top TF-IDF terms per category align clearly with intuitive category vocabulary (Electronics: usb, bluetooth, wireless; Books: author, review, university; Clothing & Accessories: cotton, fabric, fit), confirming the feature representation captures meaningful category signal before any model was trained.*