"""PhishShield-X – full Streamlit website.
Run locally:  streamlit run streamlit_app.py
Streamlit Cloud: set "Main file path" to streamlit_app.py
"""
import os, io, json, time
import numpy as np
import pandas as pd
import streamlit as st
from features import (normalize, encode_chars, extract_features, get_signals,
                      heuristic_score, FEATURE_NAMES)

st.set_page_config(page_title="PhishShield-X", page_icon="🛡️", layout="centered")

SAFE_T, PHISH_T = 0.30, 0.70
EXAMPLES = {
    "Normal site": "https://github.com/anthropics",
    "Fake PayPal": "http://paypal.com.account-verify.secure-login.xyz/update?id=88231",
    "IP + @ link": "http://192.168.4.7/bank/login@secure.html",
}


# ---------------- model loading ----------------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    if os.path.exists("model.keras") and os.path.exists("scaler.pkl"):
        try:
            import joblib, tensorflow as tf
            return tf.keras.models.load_model("model.keras"), joblib.load("scaler.pkl")
        except Exception as e:  # keep the site alive in demo mode
            st.session_state["load_error"] = str(e)
    return None, None


@st.cache_data
def load_metrics():
    if os.path.exists("metrics.json"):
        return json.load(open("metrics.json"))
    return None


model, scaler = load_model()
metrics = load_metrics()
MODE = "model" if model is not None else "demo"


def predict_many(urls):
    urls = [normalize(u) for u in urls]
    if model is None:
        return np.array([heuristic_score(u) for u in urls])
    c = np.array([encode_chars(u) for u in urls], dtype="int32")
    f = scaler.transform(np.array([extract_features(u) for u in urls])).astype("float32")
    if len(urls) == 1:
        return model([c, f], training=False).numpy().ravel()
    return model.predict([c, f], batch_size=512, verbose=0).ravel()


def risk_of(p):
    return "SAFE" if p < SAFE_T else "SUSPICIOUS" if p < PHISH_T else "PHISHING"


ICON = {"SAFE": "🟢", "SUSPICIOUS": "🟡", "PHISHING": "🔴"}

# ---------------- state / callbacks ----------------
st.session_state.setdefault("hist", [])
st.session_state.setdefault("go", False)
st.session_state.setdefault("url_in", "")


def trigger():
    st.session_state.go = True


def use_example(u):
    st.session_state.url_in = u
    st.session_state.go = True


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("🛡️ PhishShield-X")
    if MODE == "model":
        st.success("Deep learning model loaded")
    else:
        st.warning("Demo mode: rule-based score. Add model.keras and scaler.pkl for full detection.")
        if "load_error" in st.session_state:
            st.caption("Model load error: " + st.session_state["load_error"][:200])
    st.markdown("**Risk levels**")
    st.markdown(f"🟢 SAFE: below {SAFE_T:.0%}  \n🟡 SUSPICIOUS: {SAFE_T:.0%} – {PHISH_T:.0%}  \n🔴 PHISHING: above {PHISH_T:.0%}")
    st.caption("Only the URL text is analysed. The website is never opened.")

st.title("🛡️ PhishShield-X")
st.markdown("**Explainable, obfuscation-aware phishing URL detection** using a character-level "
            "deep model fused with engineered URL features.")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analyze URL", "📄 Batch check", "📊 Model performance", "ℹ️ How it works"])

# ---------------- tab 1: single URL ----------------
with tab1:
    st.text_input("Enter a URL", key="url_in", placeholder="https://example.com/login",
                  on_change=trigger)
    c1, c2 = st.columns([1, 3])
    c1.button("Check URL", type="primary", on_click=trigger, use_container_width=True)
    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, u) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=use_example, args=(u,), use_container_width=True, key="ex_" + name)

    url = st.session_state.url_in.strip()
    if st.session_state.go:
        st.session_state.go = False
        if len(url) < 4:
            st.error("Enter a URL with at least 4 characters.")
        elif len(url) > 2000:
            st.error("URL is too long (max 2000 characters).")
        else:
            t0 = time.perf_counter()
            p = float(predict_many([url])[0])
            ms = (time.perf_counter() - t0) * 1000
            risk = risk_of(p)
            sigs = get_signals(url)
            st.session_state.hist.insert(0, {"URL": normalize(url), "Risk": f"{ICON[risk]} {risk}",
                                             "Phishing %": round(p * 100, 2)})
            st.session_state.hist = st.session_state.hist[:10]
            st.session_state.last = (url, p, risk, sigs, ms)

    if "last" in st.session_state:
        url_l, p, risk, sigs, ms = st.session_state.last
        box = {"SAFE": st.success, "SUSPICIOUS": st.warning, "PHISHING": st.error}[risk]
        box(f"### {ICON[risk]} {risk}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Phishing probability", f"{p*100:.2f}%")
        m2.metric("Mode", "Deep model" if MODE == "model" else "Demo")
        m3.metric("Latency", f"{ms:.1f} ms")
        st.progress(min(max(p, 0.0), 1.0))
        st.caption(f"Checked: {normalize(url_l)}")

        st.subheader("Why this result")
        for s in sigs or ["No strong warning signal found in the URL text"]:
            st.write("• " + s)

        with st.expander("Extracted URL features"):
            vals = extract_features(url_l)
            st.dataframe(pd.DataFrame({"Feature": FEATURE_NAMES, "Value": [round(float(v), 3) for v in vals]}),
                         hide_index=True, use_container_width=True)
        st.caption("A high score is a warning, not proof. If unsure, do not enter passwords and "
                   "open the official site by typing its address yourself.")

    if st.session_state.hist:
        st.subheader("Recent checks")
        st.dataframe(pd.DataFrame(st.session_state.hist), hide_index=True, use_container_width=True)
        if st.button("Clear history"):
            st.session_state.hist = []
            st.session_state.pop("last", None)
            st.rerun()

# ---------------- tab 2: batch ----------------
with tab2:
    st.write("Upload a CSV with a column of URLs (up to 5,000 rows).")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")
            df = None
        if df is not None and len(df.columns):
            guess = next((c for c in df.columns if "url" in c.lower()), df.columns[0])
            col = st.selectbox("URL column", df.columns, index=list(df.columns).index(guess))
            if st.button("Run batch check", type="primary"):
                urls = df[col].dropna().astype(str).str.strip().head(5000).tolist()
                with st.spinner(f"Checking {len(urls)} URLs…"):
                    probs = predict_many(urls)
                out = pd.DataFrame({"url": urls, "phishing_probability": probs.round(4),
                                    "risk": [risk_of(x) for x in probs]})
                s = out["risk"].value_counts()
                a, b, c = st.columns(3)
                a.metric("🟢 Safe", int(s.get("SAFE", 0)))
                b.metric("🟡 Suspicious", int(s.get("SUSPICIOUS", 0)))
                c.metric("🔴 Phishing", int(s.get("PHISHING", 0)))
                st.dataframe(out, hide_index=True, use_container_width=True)
                st.download_button("Download results (CSV)", out.to_csv(index=False).encode(),
                                   "phishshield_results.csv", "text/csv")

# ---------------- tab 3: performance ----------------
with tab3:
    if not metrics:
        st.info("No metrics yet. Run `python train.py ...`; it creates metrics.json and this tab fills in automatically.")
    else:
        st.write("Results on the held-out 15% test split.")
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        b.metric("Precision", f"{metrics['precision']*100:.2f}%")
        c.metric("Recall", f"{metrics['recall']*100:.2f}%")
        d, e, f = st.columns(3)
        d.metric("F1-score", f"{metrics['f1']*100:.2f}%")
        e.metric("ROC-AUC", f"{metrics['roc_auc']*100:.2f}%")
        if "latency_ms_per_url" in metrics:
            f.metric("Latency / URL", f"{metrics['latency_ms_per_url']:.1f} ms")
        if "obfuscated_phishing_recall" in metrics:
            st.metric("Recall on obfuscated phishing URLs", f"{metrics['obfuscated_phishing_recall']*100:.2f}%")
        cm = metrics["confusion_matrix"]
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(cm, index=["Actual legitimate", "Actual phishing"],
                                  columns=["Predicted legitimate", "Predicted phishing"]),
                     use_container_width=True)

# ---------------- tab 4: how it works ----------------
with tab4:
    st.markdown("""
**Pipeline**

1. **Preprocess**: the URL is cleaned and normalised (a missing scheme is added).
2. **Two views of the URL**
   - *Character-level*: each character is embedded and a 1-D CNN learns suspicious text patterns.
   - *Engineered features*: lexical, structural and security features (below), standardised.
3. **Feature fusion**: both views are concatenated and passed through dense layers.
4. **Sigmoid output**: gives P(phishing | URL), mapped to SAFE / SUSPICIOUS / PHISHING.
5. **Explanation**: rule-based signals show what looks suspicious.
""")
    st.markdown("**Engineered features**")
    st.write(", ".join(FEATURE_NAMES))
    st.markdown("""
**Limitations**

- Looks only at the URL text, so a clean-looking URL on a hacked legitimate site can be missed.
- Trained on a fixed dataset; new phishing styles can lower accuracy over time.
- The explanation signals are rules, not true feature attribution.
- This is a support tool, not a guarantee of safety.
""")
