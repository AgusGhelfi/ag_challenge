# Technical challenge
## Setup and Execution

Follow these steps to set up the environment and run the API:

1. **Create the virtual environment:**  python -m venv .env_challenge
2. **Activate the environment:** .env_challenge\Scripts\activate
3. **Install all dependencies:** pip install -r requirements.txt
4. **Run the API:** uvicorn app.main:app --reload --port 8080
5. **Interact with the different endpoints:** open http://127.0.0.1:8080/docs

## 1. Exploratory Data Analysis (EDA) and Data Preparation

When performing the initial exploratory analysis, a clear class imbalance is observed, with the ASSET_DISCARDED category (intended to be class 0) being the minority. To detect characteristics that could serve as future features, languages were analyzed by category using groupid, as well as the word count (which showed several outliers across various classes) and the count of special characters (which also presented outliers, though their mean was quite similar).

### Dataset Split
Targets were defined based on the challenge requirements to identify positive and negative classes at each stage. A stratified split (Train/Validation/Test) was applied to maintain class proportions across all sets, ensuring the same split is valid for both models and eliminating the risk of data leakage between stages.
* **Stage 1 (Asset Classification):** 
    * `0` (Discarded): if `groupid == 2`.
    * `1` (Asset): otherwise.
* **Stage 2 (Suspicion Scoring):**
    * `0` (Legal): with `groupid` 3 and 5.
    * `1` (Suspicious): with `groupid` 4, 6, and 7.

### Feature Engineering - Embedding
The **`paraphrase-multilingual-MiniLM-L12-v2`** model from Sentence-Transformers was selected because the titles in the dataset and those found on various pages are in many languages; this model guarantees that titles with the same semantic meaning have close vectors, regardless of the language.
I used the "mini" version because I do not have a GPU on my computer, so the faster the inference with less hardware cost, the better. I also tested adding some extra features to the different models alongside the embedding:
* **Special Characters:** Counts non-alphanumeric and non-whitespace characters.
* **Title Length (title_len):** Length of the title.
* **Uppercase Ratio (caps_ratio):** Calculates the ratio of uppercase letters relative to total string length.

Master .parquet files were generated to ensure that embeddings and labels remained synchronized.

## 2. Stage 1: Asset Classifier

The objective was to filter non-assets adn discard them. Both XGBoost and Neural Networks (MLP) with PyTorch were tested, with and without extra features. The best input combination for this model was embedding + special characters.
I ultimately opted for the Neural Network with StandardScaler so that all features have a mean of 0 and a standard deviation of 1 to help the activation function.
Different hyperparameter values were tested for both models, but the decision was made to choose the Network due to its metrics, as my main objective in Stage 1 was to maximize the Recall of the Asset class. At Red Points, the opportunity cost of discarding a potential infringement (False Negative) is critical; if something does not pass this filter, it is lost forever.
However, it was a trade-off between Recall and F1-Score to ensure that the filtering was efficient and did not saturate Stage 2 with unnecessary noise.

## 3. Stage 2: Suspicion Scorer

In this stage, in a first approch it was decided to no longer consider non-assets but developing an extra analysis at the end I use them to train as class 0(better explain in the eval_readme). The goal is to classify whether an identified Asset is suspicious of infringement.
XGBoost was used after a comparison with a neural network where, at first glance, the metrics were not as expected. RobustScaler was used for the standardization of embedding + special characters + title length + caps_ratio.
In this stage, the main metric is Precision. Since marking a product as suspicious can lead to the removal of listings, we want the model to have high certainty when it triggers an alert.
* **Data Augmentation:** Gaussian noise addition was experimented for both stages (as it was the fastest method) during training to improve robustness. However, there were no improvements. In the future, other augmentation techniques using Language Models (LLMs) could be tested to generate semantic and syntactic variations of the titles, like sintetic data.

## 4. Top-K Similarity Search

A vectorized search with NumPy is used to calculate similarity between the input embedding and the brand reference base. FAISS could have been used to perform an indexed search, but since it was not a large dataset, NumPy's response speed is correct.

## 5. API Architecture

The API was developed with **FastAPI** because it is the library I have used whenever I had to perform orchestrations. The pipeline first executes Stage 1. If the model determines that the listing is not a brand asset (`is_asset: false`), the system cuts the execution flow immediately. As it is not an Asset, the calculation of Stage 2 attributes (such as caps_ratio and title_len) and the XGBoost model inference are omitted. For items that are not Assets, the `suspicion_flag` field is returned as `null`.

**Persistence Strategy**: To comply with the requirement for result persistence upon API restarts, an integrated relational database was implemented. SQLite is used through a physical file (`metadata.db`) that guarantees data persists on the server's hard drive. When the API runs for the first time, there are already three queries in the history in case the user wants to test other functionalities before using the predict endpoint.

In `main.py`:
1. **Endpoint `/predict`:** Each request to this endpoint opens a database session. To use it, a title must be provided, and it will return a JSON indicating whether it is an asset, the maximum similarity score, and the top-3 similar titles with their respective scores.
2. **Endpoint `/history`:** Allows analysts to review the last N predictions made (the number of recent predictions must be provided).
3. **Endpoint `/filter`:** Implements filtering logic at the database level, allowing the user to quickly search for listings that exceed a specific similarity threshold by entering a threshold and the stage. If 2 is entered in the stage section, it only searches among those that are assets.
4. **Endpoint `/metadata`:** Returns the paths of the models, the scalers used, and the evaluation metrics obtained from the test set (`test_master.parquet`).

* **JSON Serialization:** Since the similarity ranking (`top_k`) is a complex data structure, it is stored in the database as a JSON string (`top_k_json`). A property was implemented in the SQLAlchemy model to automatically deserialize this data when querying the history.

## Structure of the project

```text
.
├── app/
│   ├── main.py            # API FastAPI (Endpoints: predict, history,filter, metadata)
│   ├── pipeline.py        # model orchestration and inferences
│   └── database.py        # SQLite (metadata.db)
├── data/
│   ├── reference_listings.csv #original dataset
│   ├── labels.tsv              #original label mapping
    ├── data_test.tsv    # generated and use before embeddings generation for EDA
    ├── data_test.tsv    # generated and use before embeddings generation for EDA
    ├── data_test.tsv    # generated and use before embeddings generation for EDA
│   ├── test_master.parquet    # test with embeddings and features(unseen)
│   ├── train_master.parquet   # Train with embeddings and features, use to train the models
│   └── val_master.parquet     # Validation with embeddings and features, use to validate the models
├── models/
│   ├── best_model_stage1.pth  # NN Stage 1 (Asset Classifier)
│   ├── scaler_nn.joblib       # Scaler Robust para Stage 1
│   ├── scaler_stage2.pkl    # XGBoost (Suspicion classifier)
│   └── scaler_stage2.joblib   # StandardScaler para Stage 2
├── EDA_and_training/
│   └── eda_and_training.ipynb  
├── metadata.db
├── requirements.txt
├── EVAL_README.md
└── README.md 

