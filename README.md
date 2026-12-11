# Does recent card activity help detect credit card fraud?

I compared three logistic regression models to test whether recent card activity and merchant risk improve detection beyond purchase amount alone using [synthetic transaction data from Kaggle](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026).

## Overview

Adding the previous 24-hour transaction count reduced fraud caught in the top 100 validation alerts from 4 to 2. Adding merchant risk score raised it to 7 and produced the highest validation average precision (0.0402). On the separate test set, the selected model caught 9 of 68 fraud cases in 100 alerts.

## Data and preparation

The CSV contains 20,000 transactions, including 339 fraudulent (1.695%) and 19,661 legitimate transactions. Its 26 columns include the transaction ID, the binary fraud label, and 24 candidate predictors (13 numeric, five text categories, and six Boolean indicators). All IDs were unique. I retained all rows after checking for missing values, exact duplicates, negative amounts or transaction counts, and invalid labels. The three model inputs were numeric and required no categorical encoding.

I used stratified splits with seed 42 to create training (12,000 rows, 203 fraud cases), validation (4,000 rows, 68 fraud cases), and test sets (4,000 rows, 68 fraud cases). I fitted the scaler and each logistic regression on the training rows. The transaction ID served only as an identifier.

## Visualization

![Purchase amount and merchant risk by fraud label in training](figures/training-distributions.png)

Purchase amounts overlapped substantially, with medians of 57.27 USD for legitimate transactions and 72.60 USD for fraud. Merchant risk showed a larger visible shift, with median scores of 35.6 and 48.0, respectively. Each plot uses shared bins and percentages within each class. The purchase amount axis is logarithmic.

Three recent transactions was the most common count in both groups. About 11% of fraudulent training transactions had a count of six, compared with 6% of legitimate ones. Payment channel was explored separately in the notebook.

| Training channel | Transactions | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| Online | 4,126 | 85 | 2.06% |
| POS | 3,124 | 48 | 1.54% |
| Contactless | 2,022 | 26 | 1.29% |
| In-App | 1,927 | 29 | 1.50% |
| ATM | 801 | 15 | 1.87% |

## Training and validation

I used logistic regression to rank transactions by estimated fraud probability. All three models used the same training rows, default classifier settings and standardization. With rare fraud, labeling every transaction legitimate would yield 98.305% accuracy and catch zero fraud cases. I selected the model with the highest validation average precision, which summarizes ranking performance across score cutoffs. I also measured how many fraud cases a reviewer could find within the top 100 alerts.

| Validation model and features | Average precision | Fraud caught in 100 | Precision at 100 | Recall at 100 |
|---|---:|---:|---:|---:|
| A · Purchase amount | 0.0216 | 4 | 4% | 5.88% |
| B · Amount + 24-hour count | 0.0195 | 2 | 2% | 2.94% |
| C · Amount + count + merchant risk | 0.0402 | 7 | 7% | 10.29% |

![Fraud caught in 100 validation alerts by model](figures/validation-alerts.png)

## Final test results

I scored the test set with the fitted model selected by validation average precision.

| Selected model | Average precision | Fraud caught in 100 | Precision at 100 | Recall at 100 |
|---|---:|---:|---:|---:|
| C | 0.0792 | 9 | 9% | 13.24% |

## Conclusions and future work

Recent activity alone did not improve validation performance on this split. Merchant risk improved the ranking when added to amount and recent activity. Of the final model's 100 test alerts, 91 were legitimate transactions, and 59 of the 68 fraud cases were missed. An earlier exploratory analysis had already examined these test rows. Repeating the comparison across splits, testing different review budgets, and evaluating on fresh labeled transactions would show how well the findings generalize.

## Reproduce the analysis and figures

1. Download and extract the Kaggle CSV linked above.
2. Open [the project notebook](Final_Project_Credit_Card_Fraud.ipynb) in Google Colab and upload the CSV as `credit_card_fraud_2026.csv` in the working directory. The analysis uses Python, pandas, NumPy, Matplotlib, seaborn and scikit-learn.
3. Run the notebook from top to bottom. **README figure 1** generates the two training histograms from the CSV. **README figure 2** reads the fraud counts from the calculated validation table and plots them. Both cells save their PNGs in the `figures/` folder used by this README.

I used ChatGPT to help write and explain the code and organize the report. [Scikit-learn documentation](https://scikit-learn.org/stable/)
