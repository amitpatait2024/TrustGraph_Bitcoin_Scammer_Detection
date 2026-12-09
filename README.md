# TrustGraph: Detecting Scammers in the Bitcoin OTC Trust Network

A machine learning mini project that finds suspicious traders on a peer-to-peer Bitcoin marketplace using only the ratings traders give each other, with **no fraud labels**.

The ratings are modelled as a trust network with **NetworkX**, ten behavioural features are extracted for every trader, and an **Isolation Forest** scores how unusual each trader is. The results are served in an interactive **Streamlit** web app.

---

## Problem

Bitcoin OTC is an over-the-counter marketplace where people trade Bitcoin directly with each other. There is no bank in the middle and Bitcoin payments cannot be reversed, so the only protection is a web of trust: after every trade, members rate each other from **-10 (fraud)** to **+10 (complete trust)**.

This system can be abused by hit-and-run scammers and by groups of fake accounts that rate each other highly. The goal of this project is to flag such traders automatically from the rating network alone.

## Dataset

**Bitcoin OTC Trust Weighted Signed Network**, Stanford SNAP: https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html

| Property | Value |
| --- | --- |
| Traders (nodes) | 5,881 |
| Ratings (edges) | 35,592 |
| Period | Nov 2010 to Jan 2016 |
| Negative ratings | 10.0% |
| Traders with negative average rating | 814 (13.8%) |

Columns: `SOURCE` (rater), `TARGET` (rated trader), `RATING` (-10 to +10), `TIME` (Unix timestamp).

## Method

1. **Load and explore** the ratings with Pandas.
2. **Build a directed, weighted graph** with NetworkX (trader = node, rating = edge A to B).
3. **Engineer 10 features per trader:** in/out degree, average and spread of ratings received, share of negative ratings, average rating given, PageRank, clustering coefficient, reciprocity and active days.
4. **Scale** the features with StandardScaler.
5. **Detect anomalies** with Isolation Forest (200 trees, contamination 0.15, random_state 42).
6. **Evaluate** against a proxy label (negative average rating) and with an 80/20 train/test check.
7. **Deploy** the saved model in a Streamlit app.

## Results

| Metric | Value |
| --- | --- |
| Traders flagged | 882 (15.0%) |
| Anomaly score threshold | 0.497 |
| Precision | 0.588 |
| Recall | 0.638 |
| F1 score | 0.612 |
| Test F1 (unseen 20%) | 0.566 |

63.8% of negative-reputation traders were flagged, against only 7.2% of all other traders. Accuracy (0.888) is reported but not relied on, because flagging nobody would already give 86.2%.

Flagged traders fall into two groups: likely scammers (e.g. trader 3744, average rating -8.3) and very active honest traders (e.g. trader 35, 535 ratings and none negative). Isolation Forest finds rare behaviour, not only bad behaviour, so flags are best treated as a review list.

## Web App

The Streamlit app has five tabs:

| Tab | What it does |
| --- | --- |
| Overview | Summary figures, score distribution, flagged vs normal comparison, top-10 leaderboard |
| Investigate | Look up any trader ID: verdict, suspicion percentile, behaviour radar, rating timeline, live trust network |
| Simulator | Build a hypothetical trader with sliders and score it with the trained model |
| Network | Map of the most suspicious traders and the ratings between them |
| Model | Live contamination slider with precision, recall, F1, confusion matrix and PCA |

## Project Structure

```
TrustGraph_App/
├── app.py                      # Streamlit web app
├── requirements.txt            # Python dependencies
├── .streamlit/config.toml      # App theme
├── artifacts/                  # Saved model and data used by the app
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   ├── feature_cols.pkl
│   ├── user_features_scores.csv
│   └── edges.csv
└── Bitcoin_OTC_Scammer_Detection_Mini_Project.ipynb   # Training notebook
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

To retrain the model, open the notebook in Google Colab, upload the dataset, run all cells and replace the `artifacts/` folder with the downloaded `artifacts.zip`.

## Tech Stack

Python, Pandas, NumPy, NetworkX, scikit-learn (Isolation Forest, StandardScaler, PCA), Matplotlib, Seaborn, Plotly, Joblib, Streamlit, Google Colab.

## Limitations

- The dataset has no true fraud labels, so metrics are measured against a proxy label.
- Very active honest traders can be flagged because they are rare.
- The contamination value is an assumption that trades recall against precision.
- The data covers the platform only up to 2016.
