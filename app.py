"""
Credit Card Default Risk Checker - Streamlit app
Run locally:  streamlit run app.py
Needs credit_default_model.joblib (made by the notebook) in the same folder.
"""
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Credit Default Risk Checker", page_icon="💳", layout="wide")

# ------------------------------------------------------------------
# 1. Same cleaning + feature engineering steps as in the notebook.
#    The new customer MUST go through exactly the same steps as the
#    training data, otherwise the model gets inputs it doesn't expect.
# ------------------------------------------------------------------
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]


def clean_data(data):
    data = data.copy()
    data = data.rename(columns={"PAY_0": "PAY_1", "default.payment.next.month": "DEFAULT"})
    data = data.drop(columns=["ID"], errors="ignore")
    data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})
    return data


def add_features(data):
    data = data.copy()
    total_bill = data[BILL_COLS].clip(lower=0).sum(axis=1)
    total_paid = data[AMT_COLS].sum(axis=1)

    data["UTILIZATION"] = (data["BILL_AMT1"] / data["LIMIT_BAL"]).clip(-1, 3)
    data["PAY_RATIO"] = np.where(total_bill > 0, total_paid / total_bill.replace(0, np.nan), 1.0)
    data["PAY_RATIO"] = data["PAY_RATIO"].clip(0, 2)
    data["MONTHS_LATE"] = (data[PAY_COLS] > 0).sum(axis=1)
    data["MAX_DELAY"] = data[PAY_COLS].max(axis=1).clip(lower=0)

    data["LOG_LIMIT"] = np.log1p(data["LIMIT_BAL"])
    data["LOG_AVG_BILL"] = np.log1p(data[BILL_COLS].mean(axis=1).clip(lower=0))
    data["LOG_AVG_PAY_AMT"] = np.log1p(data[AMT_COLS].mean(axis=1))

    data = data.drop(columns=BILL_COLS + AMT_COLS + ["LIMIT_BAL"])
    return data


# ------------------------------------------------------------------
# 2. Load the saved model once (cached so it isn't reloaded on every click)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("credit_default_model.joblib")


try:
    bundle = load_model()
except FileNotFoundError:
    st.error("Model file `credit_default_model.joblib` not found. "
             "Run the notebook, download the file, and put it in the same folder as app.py.")
    st.stop()

pipeline, threshold, feature_list = bundle["pipeline"], bundle["threshold"], bundle["features"]

# ------------------------------------------------------------------
# 3. Labels for dropdowns (users pick words, the model gets the codes)
# ------------------------------------------------------------------
SEX = {1: "Male", 2: "Female"}
EDUCATION = {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"}
MARRIAGE = {1: "Married", 2: "Single", 3: "Others"}
PAY_STATUS = {-2: "No bill (card not used)", -1: "Paid in full", 0: "Paid minimum only"}
PAY_STATUS.update({k: f"{k} month{'s' if k > 1 else ''} late" for k in range(1, 9)})
MONTHS = ["September", "August", "July", "June", "May", "April"]   # month 1 = most recent
RAW_PAY_KEYS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

READABLE = {
    "MONTHS_LATE": "Number of months paid late", "MAX_DELAY": "Worst payment delay",
    "PAY_1": "Sept payment status", "PAY_2": "Aug payment status", "PAY_3": "July payment status",
    "PAY_4": "June payment status", "PAY_5": "May payment status", "PAY_6": "April payment status",
    "UTILIZATION": "Credit limit used (Sept bill / limit)", "PAY_RATIO": "Share of bills paid back",
    "AGE": "Age", "LOG_LIMIT": "Credit limit", "LOG_AVG_BILL": "Average bill",
    "LOG_AVG_PAY_AMT": "Average payment", "SEX_2": "Gender: female",
    "EDUCATION_2": "Education: university", "EDUCATION_3": "Education: high school",
    "EDUCATION_4": "Education: others", "MARRIAGE_2": "Marital status: single",
    "MARRIAGE_3": "Marital status: others",
}

# ------------------------------------------------------------------
# 4. Example customers (handy for a demo / viva)
# ------------------------------------------------------------------
DEFAULTS = {
    "LIMIT_BAL": 150000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 30,
    **{k: 0 for k in RAW_PAY_KEYS},
    **{f"BILL_AMT{i}": 40000 for i in range(1, 7)},
    **{f"PAY_AMT{i}": 2000 for i in range(1, 7)},
}
EXAMPLES = {
    "safe": {"LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
             **{k: -1 for k in RAW_PAY_KEYS},
             **dict(zip([f"BILL_AMT{i}" for i in range(1, 7)], [15000, 12000, 18000, 10000, 9000, 11000])),
             **dict(zip([f"PAY_AMT{i}" for i in range(1, 7)], [12000, 18000, 10000, 9000, 11000, 8000]))},
    "risky": {"LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 25,
              **dict(zip(RAW_PAY_KEYS, [2, 2, 0, 0, 0, 0])),
              **dict(zip([f"BILL_AMT{i}" for i in range(1, 7)], [48000, 47000, 45000, 44000, 43000, 42000])),
              **dict(zip([f"PAY_AMT{i}" for i in range(1, 7)], [0, 1000, 1500, 1500, 1500, 1500]))},
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


# ------------------------------------------------------------------
# 5. Page layout and inputs
# ------------------------------------------------------------------
st.title("💳 Credit Card Default Risk Checker")
st.write("Enter a customer's details to estimate the probability that they will **miss next month's payment**. "
         "Model: logistic regression trained on 30,000 credit card customers (UCI dataset).")

b1, b2, _ = st.columns([1, 1, 4])
b1.button("Load safe example", on_click=load_example, args=("safe",))
b2.button("Load risky example", on_click=load_example, args=("risky",))

tab1, tab2, tab3 = st.tabs(["👤 Customer profile", "📅 Payment status (last 6 months)", "💰 Bills & payments"])

with tab1:
    c1, c2 = st.columns(2)
    c1.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000, step=10000, key="LIMIT_BAL")
    c1.number_input("Age", min_value=21, max_value=79, step=1, key="AGE")
    c2.selectbox("Gender", options=list(SEX), format_func=SEX.get, key="SEX")
    c2.selectbox("Education", options=list(EDUCATION), format_func=EDUCATION.get, key="EDUCATION")
    c2.selectbox("Marital status", options=list(MARRIAGE), format_func=MARRIAGE.get, key="MARRIAGE")

with tab2:
    st.caption("How did the customer handle each monthly bill? (September is the most recent month.)")
    cols = st.columns(3)
    for i, (month, key) in enumerate(zip(MONTHS, RAW_PAY_KEYS)):
        cols[i % 3].selectbox(month, options=list(PAY_STATUS), format_func=PAY_STATUS.get, key=key)

with tab3:
    st.caption("Bill amount = what the statement said. Amount paid = what the customer actually paid that month.")
    left, right = st.columns(2)
    left.markdown("**Bill amount (NT$)**")
    right.markdown("**Amount paid (NT$)**")
    for i, month in enumerate(MONTHS, start=1):
        left.number_input(f"{month} bill", min_value=-200000, max_value=2000000, step=1000, key=f"BILL_AMT{i}")
        right.number_input(f"{month} payment", min_value=0, max_value=2000000, step=1000, key=f"PAY_AMT{i}")

# ------------------------------------------------------------------
# 6. Predict
# ------------------------------------------------------------------
st.divider()
if st.button("🔍 Check default risk", type="primary"):
    customer = {k: st.session_state[k] for k in DEFAULTS}
    prepared = add_features(clean_data(pd.DataFrame([customer])))[feature_list]
    prob = float(pipeline.predict_proba(prepared)[0, 1])
    high_risk = prob >= threshold

    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Probability of default", f"{prob:.1%}")
        st.progress(min(prob, 1.0))
        if high_risk:
            st.error(f"⚠️ HIGH RISK: likely to default (above the {threshold:.0%} cut-off)")
        else:
            st.success(f"✅ LOW RISK: likely to pay (below the {threshold:.0%} cut-off)")

    with r2:
        # Why? In logistic regression, each feature adds (coefficient x scaled value) to the risk score.
        prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
        x = prep.transform(prepared)
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        contrib = pd.Series(clf.coef_[0] * x[0], index=names)
        contrib = contrib[contrib.abs() > 0.01].sort_values(key=abs, ascending=False).head(6)

        st.markdown("**What drove this result** (compared with an average customer)")
        for feat, val in contrib.items():
            arrow = "🔺 raises risk" if val > 0 else "🔻 lowers risk"
            st.write(f"- {READABLE.get(feat, feat)}: {arrow}")

    p = prepared.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Months paid late", int(p["MONTHS_LATE"]))
    k2.metric("Worst delay", f"{int(p['MAX_DELAY'])} months")
    k3.metric("Limit used (Sept)", f"{p['UTILIZATION']:.0%}")
    k4.metric("Share of bills paid back", f"{p['PAY_RATIO']:.0%}")

st.caption("Student ML mini project. Predictions are estimates from historical data (Taiwan, 2005) "
           "and should not be used for real credit decisions.")
