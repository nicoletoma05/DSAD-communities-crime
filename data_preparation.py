""" Data preparation for the Communities and Crime dataset.

Reads data/crimedata.csv, checks its quality, keeps the complete rows,
reduces skewness, standardizes the variables and saves data/crime_clean.csv,
which is the input of factor_analysis.py and cca.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
PERCENT_VARS = [name for name in X_VARS if name.startswith("Pct")]

# Not analysed: identify the communities and color the CCA score plots
ID_VARS = ["communityname", "state"]
COLOR_VAR = "ViolentCrimesPerPop"

# A population this many times larger or smaller than the census one is suspicious
POPULATION_RATIO_LIMIT = 1.5


def print_section(title):
    """Print a visible header before each group of results."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load_data():
    """Read the raw file with the correct encoding and missing value marker."""
    # The file is not valid UTF-8; Latin-1 can decode any byte without errors
    data = pd.read_csv(RAW_FILE, encoding="latin-1", na_values="?")
    # A stray byte precedes the first column name, so it is renamed by position
    return data.rename(columns={data.columns[0]: "communityname"})


def check_structure(data):
    """Report the dataset size, the variable types and the duplicates."""
    print_section("1. STRUCTURE")
    print(f"Rows: {data.shape[0]}, columns: {data.shape[1]}")
    print(f"Fully duplicated rows: {data.duplicated().sum()}")
    print(f"Duplicated community and state pairs: {data.duplicated(ID_VARS).sum()}")
    print("\nTypes of the analysed variables:")
    print(data[ALL_VARS].dtypes.to_string())


def check_impossible_values(data):
    """Count values outside the range that each variable can logically take."""
    print_section("2. IMPOSSIBLE VALUES")
    values = data[ALL_VARS]
    upper_limit = pd.Series(np.inf, index=ALL_VARS)
    upper_limit[PERCENT_VARS] = 100

    outside = (values < 0) | (values > upper_limit)
    # Zero crimes are possible, but zero income or zero density are not
    for name in ["medIncome", "PopDens"]:
        outside[name] |= values[name] == 0

    print(pd.DataFrame({
        "min": values.min(),
        "max": values.max(),
        "impossible": outside.sum(),
        "zeros": (values == 0).sum(),
    }).round(2).to_string())


def check_crime_denominator(data):
    """Compare the census population with the one behind the crime rates."""
    print_section("3. POPULATION USED FOR THE CRIME RATES")
    # rate = count / population * 100,000, so the population can be recovered
    crime_population = data["larcenies"] / data["larcPerPop"] * 100_000
    ratio = data["population"] / crime_population
    suspicious = (ratio > POPULATION_RATIO_LIMIT) | (ratio < 1 / POPULATION_RATIO_LIMIT)

    print(f"Median ratio census / crime-rate population: {ratio.median():.3f}")
    print(f"Communities where they differ more than {POPULATION_RATIO_LIMIT} times: "
          f"{suspicious.sum()}")
    report = data[ID_VARS + ["population"]].assign(
        crime_population=crime_population.round(), ratio=ratio.round(2))
    print("\nFive largest ratios (crime rates probably overstated):")
    print(report.nlargest(5, "ratio").to_string(index=False))
    print("\nFive smallest ratios (crime rates probably understated):")
    print(report.nsmallest(5, "ratio").to_string(index=False))


def check_missing_values(data):
    """Report the missing values by variable and by state."""
    print_section("4. MISSING VALUES")
    missing = data[ALL_VARS].isna().sum()
    print("By variable:")
    print(pd.DataFrame({
        "missing": missing,
        "percent": (missing / len(data) * 100).round(2),
    }).to_string())

    incomplete = data[ALL_VARS].isna().any(axis=1)
    by_state = incomplete.groupby(data["state"]).agg(["size", "sum"])
    by_state.columns = ["communities", "incomplete"]
    by_state["percent"] = (by_state["incomplete"] / by_state["communities"] * 100).round(1)
    by_state = by_state[by_state["incomplete"] > 0]
    print("\nBy state (only states with incomplete rows):")
    print(by_state.sort_values("incomplete", ascending=False).to_string())


def keep_complete_rows(data):
    """Drop the incomplete rows and measure how the sample changes."""
    print_section("5. EFFECT OF KEEPING ONLY COMPLETE ROWS")
    is_complete = data[ALL_VARS].notna().all(axis=1)
    kept, removed = data[is_complete], data[~is_complete]

    print(f"Rows kept: {len(kept)} of {len(data)} ({len(kept) / len(data):.1%})")
    print(f"Rows removed: {len(removed)}")
    lost_states = sorted(set(data["state"]) - set(kept["state"]))
    print(f"States lost completely: {', '.join(lost_states) or 'none'}")

    # Expressed in standard deviations, so all variables are comparable and
    # the result does not depend on the sample size, unlike a p-value
    difference = (removed[ALL_VARS].mean() - kept[ALL_VARS].mean()) / data[ALL_VARS].std()
    print("\nMeans of kept and removed rows (each uses its available values):")
    print(pd.DataFrame({
        "mean_kept": kept[ALL_VARS].mean(),
        "mean_removed": removed[ALL_VARS].mean(),
        "n_removed": removed[ALL_VARS].count(),
        "difference_in_sd": difference,
    }).round(2).to_string())
    return kept.reset_index(drop=True)


def describe_variables(data):
    """Print the descriptive statistics on the original scale."""
    print_section("6. DESCRIPTIVE STATISTICS (complete rows, original scale)")
    print(data[ALL_VARS].describe().T.drop(columns="count").round(2).to_string())


def reduce_skewness(data):
    """Apply log(1 + x) to the skewed variables and compare the skewness."""
    print_section("7. SKEWNESS BEFORE AND AFTER log(1 + x)")
    transformed = data.copy()
    # log(1 + x) instead of log(x), because some crime rates are zero
    transformed[LOG_VARS] = np.log1p(data[LOG_VARS])
    print(pd.DataFrame({
        "log_applied": [name in LOG_VARS for name in ALL_VARS],
        "before": data[ALL_VARS].skew(),
        "after": transformed[ALL_VARS].skew(),
    }).round(2).to_string())
    return transformed


def plot_distributions(data, title, file_name, mark_log=False):
    """Save one histogram for each analysed variable."""
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for ax, name in zip(axes.flat, ALL_VARS):
        color = "steelblue" if name in X_VARS else "indianred"
        is_log = mark_log and name in LOG_VARS
        ax.hist(data[name], bins=40, color=color, edgecolor="white", linewidth=0.3)
        ax.set_title(LABELS[name])
        ax.set_xlabel("log(1 + value)" if is_log else "Original value")
        ax.set_ylabel("Communities")
        # Fewer ticks, so that large values such as income do not overlap
        ax.locator_params(axis="x", nbins=5)
    for ax in axes.flat[len(ALL_VARS):]:
        ax.set_visible(False)

    fig.suptitle(f"{title}\n(blue: socioeconomic conditions, red: crimes per 100,000 people)",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(PLOTS_DIR / file_name, dpi=DPI)
    plt.close(fig)


def standardize(data):
    """Transform the analysed variables into z-scores."""
    print_section("8. STANDARDIZATION")
    standardized = data[ID_VARS + ALL_VARS + [COLOR_VAR]].copy()
    standardized[ALL_VARS] = StandardScaler().fit_transform(data[ALL_VARS])

    means = standardized[ALL_VARS].mean()
    # ddof=0 matches the formula used by StandardScaler
    deviations = standardized[ALL_VARS].std(ddof=0)
    print(f"Largest absolute mean: {means.abs().max():.6f}")
    print(f"Standard deviations between {deviations.min():.6f} and {deviations.max():.6f}")
    return standardized


def main():
    """Run all data preparation steps in order."""
    PLOTS_DIR.mkdir(exist_ok=True)

    raw = load_data()
    check_structure(raw)
    check_impossible_values(raw)
    check_crime_denominator(raw)
    check_missing_values(raw)

    complete = keep_complete_rows(raw)
    describe_variables(complete)
    plot_distributions(complete, "Distributions before transformation",
                       "distributions_before.png")

    transformed = reduce_skewness(complete)
    plot_distributions(transformed, "Distributions after transformation",
                       "distributions_after.png", mark_log=True)

    clean = standardize(transformed)
    clean.to_csv(CLEAN_FILE, index=False)
    print(f"\nSaved {CLEAN_FILE.name}: {clean.shape[0]} rows, {clean.shape[1]} columns, "
          f"{clean.isna().sum().sum()} missing values")


if __name__ == "__main__":
    main()