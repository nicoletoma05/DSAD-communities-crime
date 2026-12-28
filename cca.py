# Canonical correlation analysis between socioeconomic conditions (X) and crime (Y).
# Reads data/crime_clean.csv.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import CCA
from sklearn.model_selection import KFold

from data_preparation import (CLEAN_FILE, COLOR_VAR, LABELS, OUTLIER_FLAG, POPULATION_FLAG,
                              X_VARS, Y_VARS, plot_heatmap, save_plot)

RANDOM_STATE = 42
BOOTSTRAP_SAMPLES = 1000
FOLDS = 5
# The number of pairs is limited by the smaller group of variables
N_PAIRS = min(len(X_VARS), len(Y_VARS))
PAIRS = [f"Pair {number}" for number in range(1, N_PAIRS + 1)]
# Only the first pairs are interpreted and plotted
PLOTTED_PAIRS = 3


def print_strongest_correlations(data):
    # The best single pair of variables is the reference that CCA should exceed
    correlations = data[X_VARS + Y_VARS].corr().loc[X_VARS, Y_VARS].stack()
    strongest = correlations.sort_values(key=abs, ascending=False).head(5)
    print("\n--- STRONGEST INDIVIDUAL CORRELATIONS BETWEEN X AND Y ---")
    print(strongest.round(2).to_string())


def fit_cca(data):
    # The default iteration limit is raised so that the weaker pairs converge too
    return CCA(n_components=N_PAIRS, max_iter=5000).fit(data[X_VARS], data[Y_VARS])


def paired_correlations(u, v):
    # A canonical correlation is the correlation between the two scores of a pair
    return np.array([np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(N_PAIRS)])


def canonical_correlations(data):
    return paired_correlations(*fit_cca(data).transform(data[X_VARS], data[Y_VARS]))


def test_significance(correlations, n):
    p, q = len(X_VARS), len(Y_VARS)
    rows = []
    # Each test asks whether the current pair and all the following ones are zero
    for k in range(N_PAIRS):
        wilks = np.prod(1 - correlations[k:] ** 2)
        # Bartlett's approximation turns Wilks' lambda into a chi-square statistic
        chi_square = -(n - 1 - (p + q + 1) / 2) * np.log(wilks)
        degrees = (p - k) * (q - k)
        rows.append([correlations[k], correlations[k] ** 2, wilks, chi_square, degrees,
                     stats.chi2.sf(chi_square, degrees)])
    print("\n--- CANONICAL CORRELATIONS AND WILKS' TESTS ---")
    print(pd.DataFrame(rows, index=PAIRS, columns=["r", "r_squared", "wilks", "chi_square",
                                                   "df", "p_value"]).round(3).to_string())


def compute_loadings(variables, scores):
    # Loadings are correlations, so they stay stable when the variables overlap
    return pd.DataFrame({pair: variables.corrwith(scores[pair]) for pair in PAIRS})


def interpret_pairs(data, u, v, correlations):
    # Loadings use the scores of the same group, cross-loadings those of the other group
    loadings = {"X": compute_loadings(data[X_VARS], u), "Y": compute_loadings(data[Y_VARS], v)}
    cross_loadings = {"X": compute_loadings(data[X_VARS], v),
                      "Y": compute_loadings(data[Y_VARS], u)}
    shown = PAIRS[:PLOTTED_PAIRS]
    print("\n--- CANONICAL LOADINGS ---")
    print(pd.concat(loadings)[shown].round(2).to_string())
    print("\n--- CROSS-LOADINGS ---")
    print(pd.concat(cross_loadings)[shown].round(2).to_string())

    # Variance extracted: how well a score represents the variables of its own group
    # Redundancy: how much of a group is explained by the score of the other group
    variance = pd.DataFrame({group: (table ** 2).mean() for group, table in loadings.items()})
    redundancy = variance.mul(correlations ** 2, axis=0)
    summary = pd.concat({"variance extracted": variance, "redundancy": redundancy}, axis=1)
    summary.loc["Total"] = summary.sum()
    print("\n--- VARIANCE EXTRACTED AND REDUNDANCY ---")
    print(summary.round(3).to_string())

    plot_heatmap(pd.concat(loadings.values())[shown].rename(index=LABELS),
                 "Canonical loadings", "canonical_loadings.png", figsize=(8, 9))


def cross_validate(data):
    # Weights learned on four folds are applied to the fifth, which they have not seen
    folds = KFold(FOLDS, shuffle=True, random_state=RANDOM_STATE).split(data)
    results = []
    for train, test in folds:
        test_data = data.iloc[test]
        scores = fit_cca(data.iloc[train]).transform(test_data[X_VARS], test_data[Y_VARS])
        results.append(paired_correlations(*scores))
    return np.mean(results, axis=0)


def bootstrap_intervals(data):
    # Resampling communities shows how much the correlations depend on the sample
    rng = np.random.default_rng(RANDOM_STATE)
    results = [canonical_correlations(data.iloc[rng.integers(len(data), size=len(data))])
               for _ in range(BOOTSTRAP_SAMPLES)]
    # The middle 95% of the results form the interval
    return np.percentile(results, [2.5, 97.5], axis=0)


def check_robustness(data, correlations):
    low, high = bootstrap_intervals(data)
    # The two groups of doubtful communities are left out separately
    table = pd.DataFrame({
        "all": correlations,
        "ci_low": low,
        "ci_high": high,
        "cross_validated": cross_validate(data),
        "no_outliers": canonical_correlations(data[~data[OUTLIER_FLAG]]),
        "no_mismatch": canonical_correlations(data[~data[POPULATION_FLAG]]),
    }, index=PAIRS)
    print("\n--- ROBUSTNESS OF THE CANONICAL CORRELATIONS ---")
    print(table.round(3).to_string())
    return table


def plot_correlations(table):
    fig, ax = plt.subplots(figsize=(9, 6))
    # Error bars are distances from the bar, not the limits of the interval
    errors = [table["all"] - table["ci_low"], table["ci_high"] - table["all"]]
    ax.bar(PAIRS, table["all"], yerr=errors, capsize=5, color="steelblue")
    ax.set_title("Canonical correlations with 95% bootstrap intervals")
    ax.set_xlabel("Canonical pair")
    ax.set_ylabel("Canonical correlation")
    ax.set_ylim(0, 1)
    save_plot(fig, "canonical_correlations.png")


def plot_scores(data, u, v, correlations):
    # Three equal groups by violent crime rate, used only as colors
    levels = pd.qcut(data[COLOR_VAR], 3, labels=["Low", "Medium", "High"])
    colors = {"Low": "steelblue", "Medium": "goldenrod", "High": "indianred"}
    fig, axes = plt.subplots(1, PLOTTED_PAIRS, figsize=(18, 6))
    for i, (ax, pair) in enumerate(zip(axes, PAIRS)):
        for level, color in colors.items():
            selected = levels == level
            ax.scatter(u.loc[selected, pair], v.loc[selected, pair], s=8, alpha=0.5,
                       color=color, label=level)
        ax.set_title(f"{pair}: r = {correlations[i]:.2f}")
        ax.set_xlabel(f"U{i + 1} (socioeconomic conditions)")
        ax.set_ylabel(f"V{i + 1} (crime)")
        ax.legend(title="Violent crime")
    fig.suptitle("Canonical scores of the first pairs", fontsize=15)
    save_plot(fig, "canonical_scores.png")


def main():
    data = pd.read_csv(CLEAN_FILE)

    # 1. Look at the simple correlations before combining variables
    print_strongest_correlations(data)

    # 2. Fit the CCA with all possible pairs and test their significance
    u, v = fit_cca(data).transform(data[X_VARS], data[Y_VARS])
    correlations = paired_correlations(u, v)
    test_significance(correlations, len(data))

    # 3. Interpret the pairs through loadings and explained variance
    # The sign of a pair is arbitrary, so it is set to make a higher V mean more crime
    direction = np.sign((v.T @ data[Y_VARS].to_numpy()).sum(axis=1))
    u, v = u * direction, v * direction
    u, v = pd.DataFrame(u, columns=PAIRS), pd.DataFrame(v, columns=PAIRS)
    interpret_pairs(data, u, v, correlations)

    # 4. Check whether the results depend on the sample or on doubtful communities
    robustness = check_robustness(data, correlations)

    # 5. Plot the correlations and the scores of the first pairs
    plot_correlations(robustness)
    plot_scores(data, u, v, correlations)


if __name__ == "__main__":
    main()