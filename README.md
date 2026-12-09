# Does recent card activity help detect credit card fraud?

I used logistic regression to test whether a card’s transaction count over the previous 24 hours helps identify fraud beyond purchase amount in a synthetic Kaggle dataset. [Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

## Overview

Adding recent card activity doubled the fraud cases found in 100 alerts, from 3 to 6, and raised average precision from 0.0359 to 0.0616. I compared logistic regression models on the same 4,000 held-out transactions, starting with purchase amount and then adding the transaction count from the previous 24 hours. Adding merchant risk score as a third input raised the total to 10 cases and average precision to 0.0779. Even this model caught only 10 of the 68 fraud cases available to find.

## Data

Each row in `credit_card_fraud_2026.csv` represents one synthetic transaction. The file contains 20,000 rows and 26 columns. Excluding the identifier and target leaves 24 candidate features. By CSV data type, 13 are numeric, five are text categories, and six are Boolean indicators. The target contains 339 fraudulent transactions (1.695%) and 19,661 legitimate ones (98.305%). The 24-hour window describes the activity recorded for each transaction. [Download the dataset from Kaggle](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

| Column | Role | Observed values |
| --- | --- | --- |
| `transaction_id` | Identifier used for quality checks | 20,000 unique IDs |
| `amount_usd` | Purchase amount | 1.00 to 6,872.69 USD |
| `txn_count_last_24h` | Transactions recorded in the previous 24 hours | 0 to 12 |
| `merchant_risk_score` | Merchant risk score supplied with the data | 0 to 100 |
| `is_fraud` | Target label | 0 = legitimate, 1 = fraudulent |

### Cleaning

I checked all 26 columns for missing values and all rows for exact duplicates. Neither check flagged any records. I also verified that purchase amounts and transaction counts were nonnegative and that every fraud label was either 0 or 1. I retained all 20,000 rows, including the largest purchases. A high amount alone gave me no reason to discard a transaction. I excluded the ID from training because it identifies the record. All three selected predictors were numeric and could be used without categorical encoding.

### Visualization

![Training histograms of purchase amount and merchant risk, showing the percentage of each class in shared bins](figures/training-distributions.png)

**Purchase amount (left).** The two groups overlap across most dollar ranges. The median was 57.48 USD for legitimate transactions and 66.92 USD for fraudulent ones. The log axis makes the wide range of amounts readable.

**Merchant risk (right).** Fraudulent transactions are more concentrated at higher scores. The median was 48.5 for fraudulent transactions and 35.4 for legitimate ones. Each outline sums to 100% across its bins, so the much larger legitimate class does not dominate the comparison.

Three was the most common 24-hour count in both groups. About 10% of fraudulent transactions had a count of six, compared with about 6% of legitimate ones. This suggested testing whether recent activity adds information beyond amount.

I also explored payment channel. The percentages below describe fraud within each channel in the training set. Channel was used only for exploration.

| Channel | Transactions | Fraud cases | Fraud rate |
| --- | ---: | ---: | ---: |
| Online | 5,485 | 114 | 2.08% |
| POS | 4,153 | 62 | 1.49% |
| Contactless | 2,703 | 35 | 1.29% |
| In-App | 2,576 | 40 | 1.55% |
| ATM | 1,083 | 20 | 1.85% |


### Preprocessing

I used a stratified 80/20 split with random seed 42. This gave me 16,000 training transactions (271 fraud cases) and 4,000 test transactions (68 fraud cases). For each model, a scikit-learn pipeline fitted the scaler and logistic regression on the training rows. The pair plot used an equal-sized sample from each class for visibility. Model fitting used the full training set.

## Problem formulation and training

I chose logistic regression because it gives each transaction a score that a reviewer can use to prioritize alerts. I used the default settings of `LogisticRegression()` without hyperparameter tuning or a separate validation split. Each model estimates the probability that a transaction is fraudulent. I kept the algorithm, split, and review budget fixed and added one predictor at a time.

| Model | Inputs | Comparison |
| --- | --- | --- |
| A | Purchase amount | Establish the amount-only baseline |
| B | Purchase amount + 24-hour count | Does recent activity improve on A? |
| C | Purchase amount + 24-hour count + merchant risk score | Does merchant risk improve on B? |

Labeling every transaction legitimate would yield 98.305% accuracy while missing every fraud case. I therefore used **average precision** to measure how well each model ranked fraud across score cutoffs. I also counted how many fraud cases appeared among its 100 highest-risk transactions, a fixed review budget chosen for this project.

## Results

| Model | Average precision | Fraud caught in 100 alerts | False alarms | Fraud missed | Precision at 100 | Recall at 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.0359 | 3 | 97 | 65 | 3% | 4.41% |
| B | 0.0616 | 6 | 94 | 62 | 6% | 8.82% |
| C | 0.0779 | 10 | 90 | 58 | 10% | 14.71% |

![Fraud cases caught among 100 alerts for each model](figures/test-alerts.png)

For Model C, 10 of the 100 reviewed alerts were fraudulent, giving 10% precision. Those same 10 cases accounted for 14.71% of the 68 fraud cases in the test set, giving the model its recall at 100.

## Conclusions

Recent activity helped on this test set. Adding the 24-hour count caught three more fraud cases with the same review effort. Merchant risk score added another four. Even the strongest model missed 58 fraud cases at this budget. The comparison uses one train/test split of synthetic transactions, so performance on real payments remains an open question.

## Future work

- Repeat the comparison across several stratified splits to see how consistently recent activity improves on the amount-only model.
- Compare budgets of 50, 100, and 200 alerts to quantify how many additional fraud cases and false alarms come with more review capacity.
- If comparable labeled real transactions become available, train on an earlier period and evaluate on a later one.

## How to reproduce the results

1. Download and extract the CSV from the Kaggle dataset linked above.
2. Open the project notebook (`.ipynb`) in Google Colab and upload the CSV to the Files panel. The notebook reads `/content/credit_card_fraud_2026.csv`.
3. If packages are missing, run `%pip install pandas numpy matplotlib seaborn scikit-learn` in a Colab code cell.
4. Run the cells from top to bottom. The final comparison table reports the three models on the same test rows.

## Files and software

The `figures/` folder holds the two PNGs displayed above. This README summarizes the results. The project’s Jupyter notebook contains the data checks, plots, training code, and evaluation. The input file is `credit_card_fraud_2026.csv`. I used Python in Google Colab with pandas, NumPy, Matplotlib, seaborn, and scikit-learn. I used ChatGPT to help write and explain code and organize this README.

## References

- Dataset by uditjain13. [Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
- Logistic regression and evaluation metrics. [Scikit-learn documentation](https://scikit-learn.org/stable/)
