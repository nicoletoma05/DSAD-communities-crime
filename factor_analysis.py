# Exploratory factor analysis of the socioeconomic and crime variables.
# Reads data/crime_clean.csv and saves the factor scores in data/factor_scores.csv.

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

from data_preparation import ALL_VARS, BASE_DIR, CLEAN_FILE, LABELS, plot_heatmap, save_plot

SCORES_FILE = BASE_DIR / "data" / "factor_scores.csv"
# A fixed seed makes the simulated data of the parallel analysis reproducible
RANDOM_STATE = 42
SIMULATIONS = 500
PERCENTILE = 95
# Parallel analysis suggests 2 factors and the Kaiser criterion suggests 3
COMPARED_SOLUTIONS = [2, 3]
# Two factors are kept: a third one would consist almost only of population density
FACTOR_NAMES = ["Socioeconomic disadvantage", "Crime"]

# factor_analyzer uses an argument that scikit-learn renamed; results are not affected
warnings.filterwarnings("ignore", category=FutureWarning)


def check_factorability(data):
    # Factors summarize what the variables share, so the variables must be correlated

    # Bartlett: the null hypothesis is that all correlations are zero
    chi_square, p_value = calculate_bartlett_sphericity(data)
    # KMO: values near 1 mean that the correlations come from shared factors
    kmo_by_variable, kmo_total = calculate_kmo(data)
    # Degrees of freedom of Bartlett's test: the number of distinct correlations
    degrees = len(ALL_VARS) * (len(ALL_VARS) - 1) // 2

    print("\n--- FACTORABILITY ---")
    print(f"Bartlett's test: chi-square = {chi_square:.1f}, df = {degrees}, p = {p_value:.3f}")
    print(f"KMO total: {kmo_total:.2f}")
    print("KMO by variable:")
    print(pd.Series(kmo_by_variable, index=ALL_VARS).round(2).to_string())


def eigenvalues(values):
    # An eigenvalue above 1 explains more than a single variable
    return np.linalg.eigvalsh(np.corrcoef(values, rowvar=False))[::-1]


def count_factors(data):
    # Several criteria are compared, because each can suggest a different number
    observed = eigenvalues(data)
    # Random data of the same size show how large eigenvalues get by chance
    rng = np.random.default_rng(RANDOM_STATE)
    simulated = [eigenvalues(rng.normal(size=data.shape)) for _ in range(SIMULATIONS)]
    threshold = np.percentile(simulated, PERCENTILE, axis=0)
    positions = np.arange(1, len(observed) + 1)

    # A factor is kept only if it exceeds what random data produce
    print("\n--- NUMBER OF FACTORS ---")
    print(pd.DataFrame({"observed": observed, "parallel_threshold": threshold},
                       index=positions).round(3).to_string())
    print(f"Kaiser criterion: {(observed > 1).sum()} factors")
    print(f"Parallel analysis: {(observed > threshold).sum()} factors")

    # The scree plot shows where the eigenvalues level off
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(positions, observed, "o-", color="steelblue", label="Observed eigenvalues")
    ax.plot(positions, threshold, "s--", color="indianred",
            label=f"Parallel analysis ({PERCENTILE}th percentile)")
    ax.axhline(1, color="gray", linestyle=":", label="Kaiser criterion")
    ax.set_title("Scree plot with parallel analysis")
    ax.set_xlabel("Factor number")
    ax.set_ylabel("Eigenvalue")
    ax.legend()
    save_plot(fig, "scree_plot.png")


def fit_factors(data, n_factors, rotation):
    # Minres does not require normal data, which Mardia's test rejected
    return FactorAnalyzer(n_factors=n_factors, method="minres", rotation=rotation).fit(data)


def compare_solutions(data):
    # The choice weighs the residuals against how easily the factors are interpreted

    # Each pair of variables is counted once, without the diagonal
    correlations = data.corr().to_numpy()
    above_diagonal = np.triu_indices(len(ALL_VARS), k=1)

    for n_factors in COMPARED_SOLUTIONS:
        model = fit_factors(data, n_factors, "varimax")
        # Varimax keeps the factors uncorrelated, so L * L^T gives the reproduced
        # correlations; the residual is the part of each correlation left unexplained
        residuals = (correlations - model.loadings_ @ model.loadings_.T)[above_diagonal]

        # Communality: the share of a variable explained by all factors together
        columns = [f"F{number}" for number in range(1, n_factors + 1)]
        table = pd.DataFrame(model.loadings_, index=ALL_VARS, columns=columns)
        table["communality"] = model.get_communalities()
        # Row 0 holds the sums of squared loadings; only the proportions are needed
        variance = pd.DataFrame(model.get_factor_variance()[1:], columns=columns,
                                index=["variance explained", "cumulative"])

        print(f"\n--- {n_factors} FACTORS (varimax) ---")
        # RMSR: the typical size of a residual correlation, ideally close to 0.05 or less
        print(f"RMSR: {np.sqrt((residuals ** 2).mean()):.3f}, "
              f"largest residual: {np.abs(residuals).max():.3f}")
        print(table.round(2).to_string())
        print(variance.round(3).to_string())


def compare_with_oblimin(data):
    # Varimax forces uncorrelated factors; oblimin measures how related they really are
    model = fit_factors(data, len(FACTOR_NAMES), "oblimin")
    print("\n--- CHOSEN SOLUTION WITH OBLIMIN ---")
    print(pd.DataFrame(model.loadings_, index=ALL_VARS, columns=FACTOR_NAMES)
          .round(2).to_string())
    # phi_ is the correlation matrix of the factors
    print(f"Correlation between the factors: {model.phi_[0, 1]:.3f}")


def main():
    data = pd.read_csv(CLEAN_FILE)[ALL_VARS]

    # 1. Check whether factor analysis is appropriate
    check_factorability(data)

    # 2. Choose the number of factors
    count_factors(data)
    compare_solutions(data)

    # 3. Fit the chosen solution and show its loadings
    chosen = fit_factors(data, len(FACTOR_NAMES), "varimax")
    loadings = pd.DataFrame(chosen.loadings_, index=ALL_VARS, columns=FACTOR_NAMES)
    plot_heatmap(loadings.rename(index=LABELS), "Factor loadings (varimax)",
                 "factor_loadings.png", figsize=(8, 9))

    # 4. Check whether the factors are correlated
    compare_with_oblimin(data)

    # 5. Save the score of each community on each factor
    scores = pd.DataFrame(chosen.transform(data), columns=FACTOR_NAMES)
    scores.to_csv(SCORES_FILE, index=False)
    print(f"\nSaved {SCORES_FILE.name}: {scores.shape[0]} rows, {scores.shape[1]} columns")


if __name__ == "__main__":
    main()