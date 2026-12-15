
import os
import re

import matplotlib

matplotlib.use("Agg")  # save charts to files
import matplotlib.pyplot as plt
import pandas as pd

from sentiment import analyze_sentiment

DATA_FILE = os.path.join("data", "eval_headlines.csv")
RESULTS_DIR = "results"
LABELS = ["positive", "neutral", "negative"]
COLORS = {"positive": "#22C55E", "neutral": "#94A3B8", "negative": "#EF4444"}
GREEN = "#16A34A"
GRAY = "#94A3B8"
DASHBOARD_THRESHOLD = 0.05  # same cutoff app.py uses for Positive / Negative


POSITIVE_STEMS = ("up", "rise", "rising", "gain", "growth", "grow", "profit", "record",
                  "beat", "strong", "higher", "increase", "more", "improv")
NEGATIVE_STEMS = ("down", "fall", "fell", "declin", "loss", "lose", "lower", "cut",
                  "miss", "weak", "drop", "less", "worse")


def _matches(word, stems):
    return any(word == s or (len(s) >= 3 and word.startswith(s)) for s in stems)


def keyword_baseline(headline):
    words = re.findall(r"[a-z']+", headline.lower())
    pos = sum(_matches(w, POSITIVE_STEMS) for w in words)
    neg = sum(_matches(w, NEGATIVE_STEMS) for w in words)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def mood_to_label(score, threshold):
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


# metrics

def confusion(true, pred):
    table = pd.crosstab(
        pd.Categorical(true, categories=LABELS),
        pd.Categorical(pred, categories=LABELS),
        dropna=False,
    )
    table.index.name = "Human label"
    table.columns.name = "Predicted"
    return table


def metrics(true, pred):
    true, pred = pd.Series(list(true)), pd.Series(list(pred))
    rows = {}
    for lab in LABELS:
        tp = ((pred == lab) & (true == lab)).sum()
        fp = ((pred == lab) & (true != lab)).sum()
        fn = ((pred != lab) & (true == lab)).sum()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[lab] = {"precision": precision, "recall": recall, "f1": f1, "support": int((true == lab).sum())}
    per_class = pd.DataFrame(rows).T
    accuracy = (true == pred).mean()
    macro_f1 = per_class["f1"].mean()
    return accuracy, macro_f1, per_class


# Charts

def style(ax, title):
    ax.set_title(title, fontsize=14, fontweight="bold", color="#14532D", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_confusion(table, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(table.values, cmap="Greens")
    ax.set_xticks(range(3), [l.capitalize() for l in LABELS])
    ax.set_yticks(range(3), [l.capitalize() for l in LABELS])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Human label")
    top = table.values.max()
    for i in range(3):
        for j in range(3):
            v = table.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                    color="white" if v > top / 2 else "#1F2937")
    ax.set_title(title, fontsize=14, fontweight="bold", color="#14532D", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparison(summary, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(summary))
    w = 0.38
    acc = ax.bar([i - w / 2 for i in x], summary["accuracy"] * 100, w, label="Accuracy", color=GREEN)
    f1 = ax.bar([i + w / 2 for i in x], summary["macro_f1"] * 100, w, label="Macro F1", color=GRAY)
    for bars in (acc, f1):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.0f}%", ha="center", fontsize=11)
    ax.set_xticks(list(x), summary["method"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.legend(frameon=False)
    style(ax, f"FinBERT vs. keyword baseline ({int(summary['n'].iloc[0])} labeled headlines)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class(fin, base, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(3)
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], fin.loc[LABELS, "f1"] * 100, w, label="FinBERT", color=GREEN)
    b2 = ax.bar([i + w / 2 for i in x], base.loc[LABELS, "f1"] * 100, w, label="Keyword baseline", color=GRAY)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.0f}", ha="center", fontsize=11)
    ax.set_xticks(list(x), [l.capitalize() for l in LABELS])
    ax.set_ylim(0, 110)
    ax.set_ylabel("F1 score (%)")
    ax.legend(frameon=False)
    style(ax, "F1 score by sentiment class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_threshold(sweep, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep["threshold"], sweep["accuracy"] * 100, color=GREEN, linewidth=2.5)
    best = sweep.loc[sweep["accuracy"].idxmax()]
    cur = sweep.loc[(sweep["threshold"] - DASHBOARD_THRESHOLD).abs().idxmin()]
    ax.scatter([cur["threshold"]], [cur["accuracy"] * 100], color="#EF4444", zorder=3, s=60)
    ax.annotate(f"Dashboard cutoff ±{DASHBOARD_THRESHOLD:.2f}: {cur['accuracy']*100:.0f}%",
                (cur["threshold"], cur["accuracy"] * 100), xytext=(10, -22), textcoords="offset points")
    ax.scatter([best["threshold"]], [best["accuracy"] * 100], color=GREEN, zorder=3, s=60)
    ax.annotate(f"Best ±{best['threshold']:.2f}: {best['accuracy']*100:.0f}%",
                (best["threshold"], best["accuracy"] * 100), xytext=(10, 8), textcoords="offset points")
    ax.set_xlabel("Neutral band around 0 (mood score cutoff)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    style(ax, "Labeling headlines by mood score: which cutoff works best?")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_context_pairs(ctx, path):
    ctx = ctx.sort_values("mood_score")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [COLORS[l] for l in ctx["label"]]
    ax.barh(range(len(ctx)), ctx["mood_score"], color=colors)
    ax.set_yticks(range(len(ctx)), ctx["headline"], fontsize=9)
    ax.axvline(0, color="#1F2937", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("FinBERT mood score  P(positive) - P(negative)   (bar color = human label)")
    for i, (_, r) in enumerate(ctx.iterrows()):
        mark = "FinBERT ✓" if r["finbert"] == r["label"] else "FinBERT ✗"
        kw = "keyword ✓" if r["keyword"] == r["label"] else "keyword ✗"
        ax.text(1.02, i, f"{mark}   {kw}", va="center", fontsize=9, transform=ax.get_yaxis_transform())
    style(ax, "Same word, different meaning: context test")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = pd.read_csv(DATA_FILE)
    data["label"] = data["label"].str.strip().str.lower()

    print(f"Running FinBERT on {len(data)} labeled headlines (first run may download the model)...")
    results = pd.DataFrame([analyze_sentiment(h) for h in data["headline"]])
    df = data.copy()
    df["finbert"] = results["sentiment"].values
    df["p_positive"] = results["positive"].round(3).values
    df["p_neutral"] = results["neutral"].round(3).values
    df["p_negative"] = results["negative"].round(3).values
    df["mood_score"] = results["mood_score"].round(3).values
    df["keyword"] = df["headline"].apply(keyword_baseline)
    df["finbert_correct"] = df["finbert"] == df["label"]
    df["keyword_correct"] = df["keyword"] == df["label"]

    fin_acc, fin_f1, fin_pc = metrics(df["label"], df["finbert"])
    kw_acc, kw_f1, kw_pc = metrics(df["label"], df["keyword"])
    summary = pd.DataFrame([
        {"method": "FinBERT", "accuracy": fin_acc, "macro_f1": fin_f1, "n": len(df)},
        {"method": "Keyword baseline", "accuracy": kw_acc, "macro_f1": kw_f1, "n": len(df)},
    ])

    # Accuracy by industry and subset
    breakdown = (
        df.groupby(["industry"])[["finbert_correct", "keyword_correct"]].mean()
        .rename(columns={"finbert_correct": "finbert_accuracy", "keyword_correct": "keyword_accuracy"})
    )
    subset = (
        df.groupby(["subset"])[["finbert_correct", "keyword_correct"]].mean()
        .rename(columns={"finbert_correct": "finbert_accuracy", "keyword_correct": "keyword_accuracy"})
    )

    # Threshold sweep using the dashboard's mood score formula
    sweep = pd.DataFrame([
        {"threshold": t / 100,
         "accuracy": (df["mood_score"].apply(lambda s: mood_to_label(s, t / 100)) == df["label"]).mean()}
        for t in range(0, 61, 1)
    ])

#dashboard
    sample = df[df["subset"] == "sample_dashboard"].copy()
    try:
        dates = pd.read_csv(os.path.join("data", "headlines.csv"))[["headline", "industry", "date"]]
        sample = sample.merge(dates, on=["headline", "industry"], how="left")
        human_score = sample["label"].map({"positive": 1, "neutral": 0, "negative": -1})
        sample["human_score"] = human_score
        by_date = sample.groupby(["industry", "date"]).agg(
            headlines=("headline", "count"),
            dashboard_mood=("mood_score", "mean"),
            human_avg=("human_score", "mean"),
        ).reset_index()
        by_date["dashboard_label"] = by_date["dashboard_mood"].apply(lambda s: mood_to_label(s, DASHBOARD_THRESHOLD))
        by_date["human_label"] = by_date["human_avg"].apply(lambda s: mood_to_label(s, 0.0))
        by_date["match"] = by_date["dashboard_label"] == by_date["human_label"]
        by_date = by_date.round(2)
    except FileNotFoundError:
        by_date = pd.DataFrame()

    # Save tables
    df.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False)
    df[~df["finbert_correct"]].to_csv(os.path.join(RESULTS_DIR, "finbert_errors.csv"), index=False)
    summary.round(3).to_csv(os.path.join(RESULTS_DIR, "metrics_summary.csv"), index=False)
    pd.concat({"FinBERT": fin_pc, "Keyword baseline": kw_pc}).round(3).to_csv(
        os.path.join(RESULTS_DIR, "metrics_per_class.csv"))
    sweep.round(3).to_csv(os.path.join(RESULTS_DIR, "threshold_sweep.csv"), index=False)
    if not by_date.empty:
        by_date.to_csv(os.path.join(RESULTS_DIR, "dashboard_dates_check.csv"), index=False)

    # Save charts
    plot_comparison(summary, os.path.join(RESULTS_DIR, "1_model_comparison.png"))
    plot_confusion(confusion(df["label"], df["finbert"]), "FinBERT confusion matrix",
                   os.path.join(RESULTS_DIR, "2_confusion_finbert.png"))
    plot_confusion(confusion(df["label"], df["keyword"]), "Keyword baseline confusion matrix",
                   os.path.join(RESULTS_DIR, "3_confusion_keyword.png"))
    plot_per_class(fin_pc, kw_pc, os.path.join(RESULTS_DIR, "4_f1_by_class.png"))
    plot_context_pairs(df[df["subset"] == "context_pair"], os.path.join(RESULTS_DIR, "5_context_test.png"))
    plot_threshold(sweep, os.path.join(RESULTS_DIR, "6_threshold_sweep.png"))

    #summary
    best = sweep.loc[sweep["accuracy"].idxmax()]
    ctx = df[df["subset"] == "context_pair"]
    lines = [
        "# MarketMood AI - Evaluation results",
        "",
        f"Labeled headlines: {len(df)} ({(df['label']=='positive').sum()} positive, "
        f"{(df['label']=='neutral').sum()} neutral, {(df['label']=='negative').sum()} negative)",
        "",
        "| Method | Accuracy | Macro F1 |",
        "| --- | --- | --- |",
        f"| FinBERT (ProsusAI/finbert) | {fin_acc:.1%} | {fin_f1:.2f} |",
        f"| Keyword baseline | {kw_acc:.1%} | {kw_f1:.2f} |",
        "",
        "## FinBERT per class",
        "",
        "| Class | Precision | Recall | F1 | Headlines |",
        "| --- | --- | --- | --- | --- |",
    ]
    for lab in LABELS:
        r = fin_pc.loc[lab]
        lines.append(f"| {lab} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | {int(r['support'])} |")
    lines += [
        "",
        "## Accuracy by industry",
        "",
        "| Industry | FinBERT | Keyword baseline |",
        "| --- | --- | --- |",
    ]
    for ind, r in breakdown.iterrows():
        lines.append(f"| {ind} | {r['finbert_accuracy']:.1%} | {r['keyword_accuracy']:.1%} |")
    lines += [
        "",
        f"## Context test ({len(ctx)} headlines where the same word changes meaning)",
        "",
        f"FinBERT correct: {ctx['finbert_correct'].sum()} of {len(ctx)}; "
        f"keyword baseline correct: {ctx['keyword_correct'].sum()} of {len(ctx)}",
        "",
        "## Mood score cutoff",
        "",
        f"Labeling each headline by its mood score with the dashboard cutoff (+/-{DASHBOARD_THRESHOLD}) gives "
        f"{sweep.loc[(sweep['threshold']-DASHBOARD_THRESHOLD).abs().idxmin(), 'accuracy']:.1%} accuracy; "
        f"the best cutoff in this test is +/-{best['threshold']:.2f} with {best['accuracy']:.1%}.",
        "",
        "## FinBERT errors",
        "",
        "| Headline | Human label | FinBERT | Mood score |",
        "| --- | --- | --- | --- |",
    ]
    for _, r in df[~df["finbert_correct"]].iterrows():
        lines.append(f"| {r['headline']} | {r['label']} | {r['finbert']} | {r['mood_score']:+.2f} |")
    if not by_date.empty:
        lines += ["", "## Dashboard dates: averaged mood label vs. human labels", "",
                  "| Industry | Date | Headlines | Dashboard mood | Dashboard label | Human majority | Match |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in by_date.iterrows():
            lines.append(f"| {r['industry']} | {r['date']} | {r['headlines']} | {r['dashboard_mood']:+.2f} | "
                         f"{r['dashboard_label']} | {r['human_label']} | {'yes' if r['match'] else 'no'} |")
    lines += ["", "Labels were assigned by the team. Results reflect this small test set and may change with "
              "model or library versions."]
    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print()
    print(summary.round(3).to_string(index=False))
    print()
    print(f"Saved tables, charts, and RESULTS.md to the '{RESULTS_DIR}' folder.")


if __name__ == "__main__":
    main()
