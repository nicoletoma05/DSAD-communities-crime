"""Data preparation and assumption checks for the Communities and Crime dataset.

Reads data/crimedata.csv and saves data/crime_clean.csv, which is the input of
factor_analysis.py and cca.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
RAW_FILE = BASE_DIR / "data" / "crimedata.csv"
CLEAN_FILE = BASE_DIR / "data" / "crime_clean.csv"
PLOTS_DIR = BASE_DIR / "plots"
DPI = 200

# X: socioeconomic conditions
X_LABELS = {
    "medIncome": "Median income",
    "PctPopUnderPov": "Poverty (%)",
    "PctUnemployed": "Unemployment (%)",
    "PctNotHSGrad": "No high school diploma (%)",
    "PctKids2Par": "Kids with two parents (%)",
    "PctHousOwnOcc": "Owner-occupied homes (%)",
    "PopDens": "Population density",
}
# Y: crimes per 100,000 people
Y_LABELS = {
    "murdPerPop": "Murder rate",
    "rapesPerPop": "Rape rate",
    "robbbPerPop": "Robbery rate",
    "assaultPerPop": "Assault rate",
    "burglPerPop": "Burglary rate",
    "larcPerPop": "Larceny rate",
    "autoTheftPerPop": "Auto theft rate",
}
LABELS = {**X_LABELS, **Y_LABELS}
X_VARS = list(X_LABELS)
Y_VARS = list(Y_LABELS)
ALL_VARS = X_VARS + Y_VARS
LOG_VARS = ["medIncome", "PctPopUnderPov", "PctUnemployed", "PopDens"] + Y_VARS

ID_VARS = ["communityname", "state"]
COLOR_VAR = "ViolentCrimesPerPop"  # only colors the CCA score plots
# These two columns mark communities left out in the robustness checks of the CCA
POPULATION_FLAG = "population_mismatch"
OUTLIER_FLAG = "multivariate_outlier"

POPULATION_RATIO_LIMIT = 1.5
OUTLIER_QUANTILE = 0.999
LINEARITY_PAIRS = [
    ("medIncome", "PctPopUnderPov"),
    ("robbbPerPop", "autoTheftPerPop"),
    ("PctKids2Par", "robbbPerPop"),
    ("PctKids2Par", "murdPerPop"),
]


def load_data():
    """Read the raw file with the correct encoding and missing value marker."""
    # The file is not valid UTF-8; Latin-1 can decode any byte without errors
    data = pd.read_csv(RAW_FILE, encoding="latin-1", na_values="?")
    # A stray byte precedes the first column name, so it is renamed by position
    return data.rename(columns={data.columns[0]: "communityname"})


def check_quality(data):
    """Report the size, the duplicates, the impossible and the missing values."""
    values = data[ALL_VARS]
    percentages = [name for name in X_VARS if name.startswith("Pct")]
    impossible = (values < 0).sum().sum() + (values[percentages] > 100).sum().sum()

    print("\n--- DATA QUALITY ---")
    print(f"Rows: {data.shape[0]}, columns: {data.shape[1]}")
    print(f"Duplicated communities: {data.duplicated(ID_VARS).sum()}")
    print(f"Impossible values (negative or percentages above 100): {impossible}")

    print("\nMissing values by variable:")
    print(values.isna().sum().to_string())
    incomplete = values.isna().any(axis=1)
    by_state = incomplete.groupby(data["state"]).agg(communities="size", incomplete="sum")
    print("\nIncomplete communities by state:")
    print(by_state[by_state["incomplete"] > 0].to_string())


def flag_population_mismatch(data):
    """Mark communities whose crime rates use a very different population."""
    # rate = count / population * 100,000, so the population can be recovered
    crime_population = data["larcenies"] / data["larcPerPop"] * 100_000
    ratio = data["population"] / crime_population
    mismatch = (ratio > POPULATION_RATIO_LIMIT) | (ratio < 1 / POPULATION_RATIO_LIMIT)
    complete = data[ALL_VARS].notna().all(axis=1)

    print("\n--- POPULATION USED FOR THE CRIME RATES ---")
    print(f"Median ratio census / crime-rate population: {ratio.median():.3f}")
    print(f"Communities that differ more than {POPULATION_RATIO_LIMIT} times: {mismatch.sum()}, "
          f"of which complete rows: {(mismatch & complete).sum()}")

    selected = data[ID_VARS + ALL_VARS + [COLOR_VAR]].copy()
    selected[POPULATION_FLAG] = mismatch
    return selected


def keep_complete_rows(data):
    """Drop the incomplete rows and measure how the sample changes."""
    complete = data[ALL_VARS].notna().all(axis=1)
    kept, removed = data[complete], data[~complete]
    lost_states = sorted(set(data["state"]) - set(kept["state"]))

    print("\n--- EFFECT OF KEEPING ONLY COMPLETE ROWS ---")
    print(f"Rows kept: {len(kept)} of {len(data)} ({len(kept) / len(data):.1%})")
    print(f"States lost completely: {', '.join(lost_states)}")
    # In standard deviations, the differences are comparable between variables
    difference = (removed[ALL_VARS].mean() - kept[ALL_VARS].mean()) / data[ALL_VARS].std()
    print("Mean of removed rows minus mean of kept rows, in standard deviations:")
    print(difference.round(2).to_string())
    return kept.reset_index(drop=True)


def transform(data):
    """Describe the variables and apply log(1 + x) to the skewed ones."""
    transformed = data.copy()
    # log(1 + x) instead of log(x), because some crime rates are zero
    transformed[LOG_VARS] = np.log1p(data[LOG_VARS])

    summary = data[ALL_VARS].describe().T[["mean", "std", "min", "50%", "max"]]
    summary["zeros_%"] = (data[ALL_VARS] == 0).mean() * 100
    summary["skew_before"] = data[ALL_VARS].skew()
    summary["skew_after"] = transformed[ALL_VARS].skew()
    print("\n--- DESCRIPTIVE STATISTICS AND SKEWNESS (original scale) ---")
    print(summary.round(2).to_string())
    return transformed


def plot_distributions(data, title, file_name, log_vars=()):
    """Save one histogram for each analysed variable."""
    fig, axes = plt.subplots(3, 5, figsize=(20, 11))
    axes.flat[-1].set_visible(False)  # 14 variables on 15 positions
    for ax, name in zip(axes.flat, ALL_VARS):
        ax.hist(data[name], bins=40, color="steelblue" if name in X_VARS else "indianred")
        ax.set_title(LABELS[name])
        ax.set_xlabel("log(1 + value)" if name in log_vars else "Original value")
        ax.set_ylabel("Communities")
        ax.locator_params(axis="x", nbins=5)  # avoids overlapping income labels
    fig.suptitle(f"{title} (blue: socioeconomic conditions, red: crime rates)", fontsize=16)
    save_plot(fig, file_name)


def plot_heatmap(matrix, title, file_name, figsize):
    """Save an annotated heatmap for values between -1 and 1."""
    fig, ax = plt.subplots(figsize=figsize)
    # Fixed limits keep zero white and make the colors comparable between plots
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    for (row, column), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.6 else "black")
    ax.set_title(title)
    fig.colorbar(image)
    save_plot(fig, file_name)


def save_plot(fig, file_name):
    """Save a figure in the plots folder and free its memory."""
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / file_name, dpi=DPI)
    plt.close(fig)


def check_multicollinearity(data):
    """Print the variance inflation factors inside each group of variables."""
    print("\n--- VARIANCE INFLATION FACTORS ---")
    for group, names in {"X": X_VARS, "Y": Y_VARS}.items():
        # The VIFs are the diagonal of the inverse correlation matrix
        vif = np.diag(np.linalg.inv(data[names].corr()))
        print(f"{group}:")
        print(pd.Series(vif, index=names).round(2).to_string())


def plot_linearity(data):
    """Plot relevant pairs of variables together with their linear fit."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, (x_name, y_name) in zip(axes.flat, LINEARITY_PAIRS):
        x, y = data[x_name], data[y_name]
        slope, intercept = np.polyfit(x, y, 1)
        ax.scatter(x, y, s=8, alpha=0.3, color="steelblue")
        ax.axline((0, intercept), slope=slope, color="black")
        ax.set_title(f"r = {x.corr(y):.2f}")
        ax.set_xlabel(f"{LABELS[x_name]} (z-score)")
        ax.set_ylabel(f"{LABELS[y_name]} (z-score)")
    fig.suptitle("Linearity of selected relationships (transformed data)", fontsize=15)
    save_plot(fig, "linearity.png")


def check_normality(data):
    """Run Mardia's test of multivariate normality."""
    values = data[ALL_VARS].to_numpy()
    n, p = values.shape
    centered = values - values.mean(axis=0)
    # Mardia's formulas use the covariance divided by n, not by n - 1
    inverse = np.linalg.inv(np.cov(values.T, ddof=0))
    # Diagonal: squared distance of each row to the center; the rest: pairs of rows
    products = centered @ inverse @ centered.T

    skewness = (products ** 3).mean()
    chi_square = n * skewness / 6
    degrees = p * (p + 1) * (p + 2) / 6
    kurtosis = (np.diag(products) ** 2).mean()
    normal_kurtosis = p * (p + 2)
    z = (kurtosis - normal_kurtosis) / np.sqrt(8 * normal_kurtosis / n)

    print("\n--- MULTIVARIATE NORMALITY (Mardia) AND SAMPLE SIZE ---")
    print(f"Skewness: {skewness:.2f} (normal: 0), chi-square = {chi_square:.1f}, "
          f"df = {degrees:.0f}, p = {stats.chi2.sf(chi_square, degrees):.3f}")
    print(f"Kurtosis: {kurtosis:.2f} (normal: {normal_kurtosis}), "
          f"z = {z:.1f}, p = {2 * stats.norm.sf(abs(z)):.3f}")
    print(f"Observations per variable: {n / p:.0f}")


def flag_outliers(data):
    """Mark, without removing, the communities with unusual profiles."""
    values = data[ALL_VARS]
    centered = values - values.mean()
    # Squared Mahalanobis distance: accounts for the correlations between variables
    distance = ((centered @ np.linalg.inv(values.cov())).to_numpy() * centered).sum(axis=1)
    threshold = stats.chi2.ppf(OUTLIER_QUANTILE, df=len(ALL_VARS))
    outliers = distance > threshold

    print("\n--- MULTIVARIATE OUTLIERS (Mahalanobis distance) ---")
    print(f"Threshold: {threshold:.2f}")
    print(f"Outliers: {outliers.sum()} ({outliers.mean():.1%}), "
          f"of which with population mismatch: {(outliers & data[POPULATION_FLAG]).sum()}")
    return data.assign(**{OUTLIER_FLAG: outliers})


def main():
    """Run the data preparation and the assumption checks in order."""
    PLOTS_DIR.mkdir(exist_ok=True)

    raw = load_data()
    check_quality(raw)
    complete = keep_complete_rows(flag_population_mismatch(raw))
    transformed = transform(complete)
    plot_distributions(complete, "Distributions before transformation",
                       "distributions_before.png")
    plot_distributions(transformed, "Distributions after transformation",
                       "distributions_after.png", LOG_VARS)

    clean = transformed.copy()
    clean[ALL_VARS] = StandardScaler().fit_transform(transformed[ALL_VARS])

    plot_heatmap(clean[ALL_VARS].corr().rename(index=LABELS, columns=LABELS),
                 "Correlations between the analysed variables",
                 "correlation_matrix.png", figsize=(13, 11))
    check_multicollinearity(clean)
    plot_linearity(clean)
    check_normality(clean)
    clean = flag_outliers(clean)

    clean.to_csv(CLEAN_FILE, index=False)
    print(f"\nSaved {CLEAN_FILE.name}: {clean.shape[0]} rows, {clean.shape[1]} columns")


if __name__ == "__main__":
    main()