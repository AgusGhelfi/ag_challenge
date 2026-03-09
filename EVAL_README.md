# Evaluation metrics & extra analysis

## 1. Stage 1: Asset Classifier

Below are the metrics obtained on the unseen test set (2000 listings):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Discarded (0)** | 0.76 | 0.36 | 0.48 | 239 |
| **Asset (1)** | 0.92 | **0.98** | 0.95 | 1761 |
| **Accuracy** | | | **0.91** | 2000 |

The idea of this stage was to have the highest recall possible on positive class ans it was 0.98. We successfully capture almost every single real asset. The low Recall for the Discarded class (0.36) indicates that we are letting many "non-assets" pass through to the next stage. In a production environment, this translates to increased computational cost in Stage 2, as it has to process noise that should have been filtered earlier.



## 2. Stage 2: Suspicion Scorer 

This model only evaluates what Stage 1 identifies as an Asset. Metrics on the test set (1761 items):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Legal (0)** | 0.53 | 0.62 | 0.57 | 508 |
| **Suspicious (1)** | **0.87** | 0.81 | 0.84 | 1492 |
| **Accuracy** | | | **0.76** | 1761 |

For the business, the priority is not flagging honest sellers. A 0.87 Precision means that when the system alerts Suspicious, it is correct 84% of the time. The lower metrics for the Legal class (0) are a direct result of the dataset being heavily skewed towards suspicious items in the second stage.

## Extra analysis

Performing the a deep dive into the 154 FP in the test set from Stage 1 (items that were actually ASSET_DISCARDED but labeled as Asset) I realize that the stage 2 when I don't add asset_discarded to my training then the stage 2 select them as suspicious 90% of the times:
* **Errors CORRECTED by Stage 2 (Flagged as Legal):** 16 (10.39%).
* **Errors LEAKED through Stage 2 (Flagged as Suspicious):** 138 (89.61%).

So I train again the second stage using the asset_discarded as legal titles and suspicious from stage1 FP change
* **Errors CORRECTED by Stage 2 (Flagged as Legal):** 74 (48.05%).
* **Errors LEAKED through Stage 2 (Flagged as Suspicious):** 80 (51.95%)

Stage 2 can act as a second filter if it is exposed to the noise produced by Stage 1. By including Discarded samples, the model stopped assuming that "everything that reaches Stage 2 must be an Asset. Although 48% of the leaks are correct, 51.95% still pass through. This suggests that some ASSET_DISCARDED titles are semantically almost identical to suspicious ones. 
