import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def chart_city_bar(tickets):
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(metros)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(metros)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_ylim(0, max(means.values) * 1.15)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs {means['Bengaluru']:.1f}h in Bengaluru"
    )
    return fig


def chart_resolution_hist(tickets):
    vals = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    ax.set_title(
        f"Closed tickets ({len(vals)} total) show a right-skewed tail; median {vals.median():.1f}h"
    )
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, annot=False)
    ax.set_title(
        f"Feature correlation heatmap across {len(num_df.columns)} numeric columns"
    )
    return fig