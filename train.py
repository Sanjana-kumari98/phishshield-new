"""Train the PhishShield-X fusion model (character CNN + engineered features).

Usage:
  python train.py data.csv --url-col url --label-col label [--phish-value 1]
CSV needs one URL column and one label column.
"""
import argparse, json, time, random
import numpy as np, pandas as pd, joblib
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from features import (extract_features, encode_chars, normalize,
                      MAX_LEN, VOCAB_SIZE, N_FEATS)

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--url-col", default="url")
ap.add_argument("--label-col", default="label")
ap.add_argument("--phish-value", default="1", help="label value meaning phishing")
ap.add_argument("--epochs", type=int, default=15)
args = ap.parse_args()

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED); random.seed(SEED)

# ---- 1. Preprocessing (Table III): missing, invalid, duplicates, label encoding
df = pd.read_csv(args.csv)[[args.url_col, args.label_col]].dropna()
df.columns = ["url", "label"]
df["url"] = df["url"].astype(str).str.strip()
df = df[df["url"].str.len() > 3].drop_duplicates(subset="url")
df["y"] = (df["label"].astype(str).str.lower() == str(args.phish_value).lower()).astype(int)
print("Samples:", len(df), "| phishing:", int(df.y.sum()), "| legitimate:", int((1 - df.y).sum()))

# ---- 2. Split 70 / 15 / 15 (stratified)
tr, tmp = train_test_split(df, test_size=0.30, stratify=df.y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.y, random_state=SEED)

def build(d):
    urls = [normalize(u) for u in d.url]
    return (np.array([encode_chars(u) for u in urls], dtype="int32"),
            np.array([extract_features(u) for u in urls], dtype="float32"),
            d.y.values.astype("float32"))

Xc_tr, Xf_tr, y_tr = build(tr); Xc_va, Xf_va, y_va = build(va); Xc_te, Xf_te, y_te = build(te)
scaler = StandardScaler().fit(Xf_tr)
Xf_tr, Xf_va, Xf_te = (scaler.transform(a).astype("float32") for a in (Xf_tr, Xf_va, Xf_te))

# ---- 3. Model: character branch + engineered-feature branch -> fusion
c_in = layers.Input((MAX_LEN,), name="chars")
x = layers.Embedding(VOCAB_SIZE, 32, mask_zero=False)(c_in)
x = layers.Conv1D(64, 5, activation="relu")(x)
x = layers.GlobalMaxPooling1D()(x)
f_in = layers.Input((N_FEATS,), name="feats")
f = layers.Dense(64, activation="relu")(f_in)
z = layers.Concatenate()([x, f])
z = layers.Dense(64, activation="relu")(z)
z = layers.Dropout(0.3)(z)
out = layers.Dense(1, activation="sigmoid")(z)
model = Model([c_in, f_in], out)
model.compile("adam", "binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

# class imbalance handled with class weights
w1 = len(y_tr) / (2 * y_tr.sum()); w0 = len(y_tr) / (2 * (len(y_tr) - y_tr.sum()))
model.fit([Xc_tr, Xf_tr], y_tr, validation_data=([Xc_va, Xf_va], y_va),
          epochs=args.epochs, batch_size=256, class_weight={0: w0, 1: w1},
          callbacks=[callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

# ---- 4. Evaluation on held-out test split
p = model.predict([Xc_te, Xf_te], batch_size=1024).ravel()
pred = (p >= 0.5).astype(int)
metrics = {
    "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
    "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
    "roc_auc": roc_auc_score(y_te, p), "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
}

# latency (single URL)
one = [Xc_te[:1], Xf_te[:1]]; model.predict(one, verbose=0)
t = time.perf_counter()
for _ in range(50): model.predict(one, verbose=0)
metrics["latency_ms_per_url"] = (time.perf_counter() - t) / 50 * 1000

# obfuscation robustness: recall on obfuscated phishing URLs
def obfuscate(u):
    u = normalize(u)
    scheme, rest = u.split("://", 1)
    host, _, path = rest.partition("/")
    host = "www." + host.upper()
    path = "".join(f"%{ord(c):02X}" if c.isalpha() and random.random() < 0.3 else c for c in path)
    return f"{scheme}://{host}/{path}"

ph = te[te.y == 1]
Xc_o, Xf_o, _ = build(ph.assign(url=ph.url.map(obfuscate)))
po = model.predict([Xc_o, scaler.transform(Xf_o).astype("float32")], batch_size=1024).ravel()
metrics["obfuscated_phishing_recall"] = float((po >= 0.5).mean())

model.save("model.keras"); joblib.dump(scaler, "scaler.pkl")
json.dump(metrics, open("metrics.json", "w"), indent=2)
print(json.dumps(metrics, indent=2))
