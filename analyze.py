"""Clinic no-shows: should the clinic overbook this slot?

PiPAI individual model assignment (decision tree). Simon Gu.
Run:  python analyze.py
Prints every number used in the slides and writes the files in results/.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

SEED = 42
DATA = "data/clinic_appointments.csv"

# v1 choices (see compare_settings() for how they were picked, training rows only)
FEATURES = ["prior_no_shows", "sms_reminder", "lead_time_days",
            "distance_miles", "new_patient", "age"]          # appointment_hour left out
DEPTH = 3
MIN_LEAF = 5
CLASS_WEIGHT = {0: 1, 1: 2}   # a missed no-show costs $120, a wasted overbook $60 -> count no-shows twice

# value per appointment, from the assignment's cost table
V_HOLD_CAME = 0
V_OVERBOOK_CAME = -60
V_HOLD_NOSHOW = -120
V_OVERBOOK_NOSHOW = 0

APPTS_PER_YEAR = 20_000   # ASSUMPTION: 80 appointments a day x 250 clinic days

NEW = {
    "D": dict(lead_time_days=21, prior_no_shows=1, age=27, distance_miles=9.5,
              sms_reminder=0, new_patient=1, appointment_hour=15),
    "E": dict(lead_time_days=3, prior_no_shows=0, age=61, distance_miles=2.0,
              sms_reminder=1, new_patient=0, appointment_hour=9),
}


def load():
    df = pd.read_csv(DATA)
    y = (df["no_show"] == "no-show").astype(int)
    X = df.drop(columns="no_show")
    return df, X, y


def fit_tree(X, y):
    return DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=MIN_LEAF,
                                  class_weight=CLASS_WEIGHT, random_state=0).fit(X[FEATURES], y)


def value(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    v = np.where(y_pred == 1,
                 np.where(y_true == 1, V_OVERBOOK_NOSHOW, V_OVERBOOK_CAME),
                 np.where(y_true == 1, V_HOLD_NOSHOW, V_HOLD_CAME))
    return int(v.sum())


def scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tn + tp) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, accuracy=acc, precision=prec, recall=rec)


def compare_settings(Xtr, ytr):
    """How v1's settings were chosen: 5-fold CV x 10 repeats on the training rows only."""
    all7 = FEATURES + ["appointment_hour"]
    rows = []
    for feats, fname in [(all7, "all 7 features"), (FEATURES, "6, no appointment_hour")]:
        for w, wname in [(None, "equal"), (CLASS_WEIGHT, "no-shows x2")]:
            for d in [2, 3, 4, 5]:
                acc, val = [], []
                for rep in range(10):
                    for a, b in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xtr, ytr):
                        m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=MIN_LEAF, class_weight=w,
                                                   random_state=0).fit(Xtr.iloc[a][feats], ytr.iloc[a])
                        p = m.predict(Xtr.iloc[b][feats])
                        acc.append((p == ytr.iloc[b].values).mean())
                        val.append(value(ytr.iloc[b], p) / len(b))
                rows.append((fname, wname, d, np.mean(acc), np.mean(val)))
    return pd.DataFrame(rows, columns=["features", "weighting", "depth", "CV accuracy", "CV $ per appt"])


def leaf_path(model, row):
    """Plain-language path from the root to the leaf this appointment lands in."""
    t = model.tree_
    x = pd.DataFrame([row])[FEATURES].values
    node, steps = 0, []
    while t.children_left[node] != -1:
        f, thr = FEATURES[t.feature[node]], t.threshold[node]
        if x[0, t.feature[node]] <= thr:
            steps.append(f"{f} <= {thr:g}")
            node = t.children_left[node]
        else:
            steps.append(f"{f} > {thr:g}")
            node = t.children_right[node]
    return node, steps


def node_counts(model, X, y):
    """Real training appointments and no-shows reaching each node (the fitted weights double no-shows)."""
    path = model.decision_path(X[FEATURES]).toarray().astype(bool)
    n = path.sum(0)
    ns = path[np.asarray(y) == 1].sum(0)
    return n, ns


def leaf_table(model, X, y):
    n, ns = node_counts(model, X, y)
    rows = []
    for node in range(model.tree_.node_count):
        if model.tree_.children_left[node] != -1:
            continue
        # find path to this leaf
        steps, cur = [], node
        parent = {c: (i, "L") for i, c in enumerate(model.tree_.children_left) if c != -1}
        parent.update({c: (i, "R") for i, c in enumerate(model.tree_.children_right) if c != -1})
        while cur != 0:
            par, side = parent[cur]
            f, thr = FEATURES[model.tree_.feature[par]], model.tree_.threshold[par]
            steps.append(f"{f} {'<=' if side == 'L' else '>'} {thr:g}")
            cur = par
        pred = "no-show -> overbook" if model.tree_.value[node][0].argmax() == 1 else "show -> hold"
        rows.append((node, " and ".join(reversed(steps)), n[node], ns[node], f"{ns[node] / n[node]:.0%}", pred))
    return pd.DataFrame(rows, columns=["leaf", "path", "train appts", "no-shows", "no-show rate", "v1 says"])


def decide(model, appointment):
    """Rule: overbook the slot if v1 predicts a no-show, otherwise hold it."""
    pred = model.predict(pd.DataFrame([appointment])[FEATURES])[0]
    return "overbook" if pred == 1 else "hold"


def main():
    df, X, y = load()
    print(f"Data: {len(df)} appointments, {y.sum()} no-shows ({y.mean():.1%})")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    print(f"Split (seed {SEED}, stratified): {len(Xtr)} train ({ytr.mean():.1%} no-show) / "
          f"{len(Xte)} test ({yte.mean():.1%} no-show)")

    print("\n=== How the settings were chosen (training rows only, 5-fold CV x 10) ===")
    cmp = compare_settings(Xtr, ytr)
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"))
    print(f"training-row baseline (hold everything): ${V_HOLD_NOSHOW * ytr.mean():.2f} per appt")

    model = fit_tree(Xtr, ytr)
    print(f"\n=== v1 tree: depth {DEPTH}, min {MIN_LEAF} appointments per leaf, "
          f"no-shows weighted x2, features {FEATURES} ===")
    print(export_text(model, feature_names=FEATURES, class_names=["show", "no-show"]))
    print("leaves, with real (unweighted) training counts:")
    print(leaf_table(model, Xtr, ytr).to_string(index=False))
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("feature importance:", ", ".join(f"{k} {v:.2f}" for k, v in imp.items() if v > 0))
    print("not used by the tree:", ", ".join(k for k, v in imp.items() if v == 0) or "none")

    print("\n=== Test appointments (120, never used in fitting) ===")
    base_pred = np.zeros(len(yte), dtype=int)
    v1_pred = model.predict(Xte[FEATURES])
    tab = pd.DataFrame([scores(yte, base_pred), scores(yte, v1_pred)], index=["baseline (hold all)", "v1"])
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
    print("baseline precision is undefined: it never predicts a no-show")
    tr_acc = (model.predict(Xtr[FEATURES]) == ytr).mean()
    te_acc = (v1_pred == yte).mean()
    print(f"v1 accuracy: training {tr_acc:.3f}, test {te_acc:.3f} (gap {tr_acc - te_acc:+.3f})")

    print("\n=== Decision rule on the two upcoming appointments ===")
    for name, appt in NEW.items():
        node, steps = leaf_path(model, appt)
        n_node, ns_node = node_counts(model, Xtr, ytr)
        print(f"{name}: leaf {node} ({' and '.join(steps)}); {n_node[node]} training appts in this leaf, "
              f"{ns_node[node]} no-show(s) ({ns_node[node] / n_node[node]:.0%}) -> {decide(model, appt).upper()}")

    print("\n=== Value on the test appointments ===")
    vb, vv = value(yte, base_pred), value(yte, v1_pred)
    n = len(yte)
    print(f"baseline (hold every slot): total ${vb:,}, ${vb / n:.2f} per appointment")
    print(f"v1 (overbook predicted no-shows): total ${vv:,}, ${vv / n:.2f} per appointment")
    diff = (vv - vb) / n
    print(f"v1 better by ${diff:.2f} per appointment")
    print(f"per year at {APPTS_PER_YEAR:,} appointments (ASSUMPTION: 80 a day x 250 days): "
          f"baseline ${vb / n * APPTS_PER_YEAR:,.0f}, v1 ${vv / n * APPTS_PER_YEAR:,.0f}, "
          f"difference ${diff * APPTS_PER_YEAR:,.0f}")
    print(f"v1 overbooks {v1_pred.sum()} of {n} test slots: {((v1_pred == 1) & (yte.values == 1)).sum()} filled a no-show, "
          f"{((v1_pred == 1) & (yte.values == 0)).sum()} double-booked a patient who came")

    # files
    fig, ax = plt.subplots(figsize=(18, 8))
    anns = plot_tree(model, feature_names=FEATURES, class_names=["show", "no-show"], filled=True,
                     impurity=False, proportion=False, rounded=True, fontsize=10, ax=ax)
    anns = [a for a in anns if a.get_text().strip() not in ("True", "False")]   # keep only node boxes
    n_node, ns_node = node_counts(model, Xtr, ytr)
    for node, ann in enumerate(anns):   # plot_tree draws nodes in node-id order
        t = model.tree_
        lines = []
        if t.children_left[node] != -1:
            lines.append(f"{FEATURES[t.feature[node]]} <= {t.threshold[node]:g}")
        noun = "no-show" if ns_node[node] == 1 else "no-shows"
        if t.children_left[node] != -1:
            lines.append(f"{n_node[node]} appts, {ns_node[node]} {noun} ({ns_node[node] / n_node[node]:.0%})")
        else:
            lines += [f"{n_node[node]} appts", f"{ns_node[node]} {noun} ({ns_node[node] / n_node[node]:.0%})"]
        if t.children_left[node] == -1:
            lines.append("OVERBOOK" if t.value[node][0].argmax() == 1 else "HOLD")
        ann.set_text("\n".join(lines))
    ax.set_title("v1 decision tree, training appointments (left branch = yes, right = no)", fontsize=12)
    fig.tight_layout()
    fig.savefig("results/tree.png", dpi=200)
    pd.DataFrame({"actual": np.where(yte == 1, "no-show", "show"),
                  "v1": np.where(v1_pred == 1, "no-show", "show")},
                 index=Xte.index).to_csv("results/test_predictions.csv")
    tab.to_csv("results/test_scores.csv")
    print("\nWrote results/tree.png, results/test_predictions.csv, results/test_scores.csv")


if __name__ == "__main__":
    main()
