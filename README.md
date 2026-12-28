# Socioeconomic Conditions and Crime in US Communities

**Team:** Toma Nicole, Tudor Roberto

**Group:** 1097

Software Development for Data Analysis project: exploratory factor analysis (EFA) and canonical correlation analysis (CCA).

## 1. Research question

> What latent themes underlie the socioeconomic and crime profiles of US communities, and how strongly are socioeconomic conditions associated with crime?

The question has two parts, and each one needs a different method:

- **EFA** looks for a few hidden themes behind many correlated variables, so it answers the first part.
- **CCA** measures the association between two groups of variables analysed together, so it answers the second part.

## 2. Dataset

- **Source:** [Communities and Crime Unnormalized (Kaggle, kkanda)](https://www.kaggle.com/datasets/kkanda/communities%20and%20crime%20unnormalized%20data%20set), originally published in the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/211)
- **License:** CC BY-NC-SA 4.0 (Kaggle version)
- **Period:** socioeconomic data from the 1990 US Census, crime data from the 1995 FBI Uniform Crime Reports
- **Size:** 2,215 communities and 147 columns, of which 14 are analysed

| Group | Variable | Meaning |
|---|---|---|
| X | `medIncome` | Median household income |
| X | `PctPopUnderPov` | People below the poverty level (%) |
| X | `PctUnemployed` | Unemployment (%) |
| X | `PctNotHSGrad` | Adults without a high school diploma (%) |
| X | `PctKids2Par` | Children living with two parents (%) |
| X | `PctHousOwnOcc` | Owner-occupied homes (%) |
| X | `PopDens` | Population density |
| Y | `murdPerPop` | Murders |
| Y | `rapesPerPop` | Rapes |
| Y | `robbbPerPop` | Robberies |
| Y | `assaultPerPop` | Assaults |
| Y | `burglPerPop` | Burglaries |
| Y | `larcPerPop` | Larcenies |
| Y | `autoTheftPerPop` | Auto thefts |

X contains the socioeconomic conditions. Y contains the crimes, all measured per 100,000 people.

## 3. Data preparation and assumption checks

### Preparation

- **Quality:** there are no duplicated communities and no impossible values.
- **Missing values:** they appear almost only in the rape rate (208 communities) and are concentrated in a few states. We kept the 1,988 complete rows (89.8%). We did not impute, because whole states had no rape data on which to base the estimates.
- **Effect of the removal:** the removed communities have more owner-occupied homes (by 0.50 standard deviations). All other differences are at most 0.32 standard deviations.
- **Transformation:** log(1 + x) was applied to all crime rates and to income, poverty, unemployment and density, because they were right-skewed (skewness above 1). For example, the skewness of density changed from 4.46 to -0.19.
- **Standardization:** all variables were converted to z-scores, because their scales are very different.

### Assumptions

| Check | Result | Consequence |
|---|---|---|
| Multicollinearity | Highest VIF: 9.14 (poverty) and 6.21 (income); all others below 4 | We interpret loadings, not raw CCA weights |
| Linearity | Relations are approximately linear, but zeros form separate bands | Results for murder need caution |
| Multivariate normality | Rejected by Mardia's test (p < 0.001) | p-values are approximate, so we focus on effect sizes |
| Sample size | 142 observations per variable | Correlations are estimated precisely |
| Multivariate outliers | 65 communities (3.3%) | Kept, and their effect is tested in the CCA |

![Correlation matrix](plots/correlation_matrix.png)

The variables are clearly correlated, both inside each group and between the groups. Income and poverty carry almost the same information (r = -0.91). The strongest correlation between X and Y is the one between children living with two parents and burglary (r = -0.70). Population density is the variable least connected to the others.

## 4. Exploratory factor analysis

### Method

The EFA uses all 14 variables and minres extraction, which does not require normal data. The main solution uses varimax rotation, which makes the factors easier to read.

The data are suitable for factor analysis: the total KMO is 0.91, and the lowest value for a single variable is 0.76 (density). Bartlett's test is also significant (chi-square = 22,938.2, df = 91, p < 0.001), although this is expected in a large sample.

### Number of factors

![Scree plot](plots/scree_plot.png)

The two criteria disagree because of the third eigenvalue, 1.061:

- the **Kaiser criterion** suggests 3 factors, because this value is just above 1;
- **parallel analysis** suggests 2 factors, because random data of the same size reach 1.103.

| | 2 factors | 3 factors |
|---|---|---|
| RMSR | 0.053 | 0.037 |
| Largest residual | 0.241 | 0.130 |
| Variance explained | 61.4% | 67.6% |
| Communality of population density | 0.18 | 0.84 |

**We chose 2 factors.** The third factor has only one high loading, population density (0.90), and one variable does not form a common theme. The choice has a cost: the residuals are larger, and density remains poorly explained.

### Results and interpretation

![Factor loadings](plots/factor_loadings.png)

- **Socioeconomic disadvantage** (32.6% of the variance): low income (-0.94), poverty (0.93), unemployment (0.77), few children with two parents (-0.73) and no high school diploma (0.71).
- **Crime** (28.8% of the variance): mainly robbery (0.88), auto theft (0.82) and burglary (0.73). All seven crimes load higher on this factor than on the first one.

Six variables have loadings above 0.40 in absolute value on **both** factors: children with two parents, owner-occupied homes, rape, assault, burglary and larceny. The two themes are therefore not completely separate.

The weakest communalities are those of population density (0.18), rape (0.41), owner-occupied homes (0.44) and murder (0.45).

### Oblimin check

Varimax forces the factors to be uncorrelated. With oblimin, which lets them correlate, the correlation between the factors is **0.515** and their interpretation stays the same. Disadvantage and crime are different themes, but they are related, which helps explain the shared loadings.

## 5. Canonical correlation analysis

### Method

CCA finds the combination of socioeconomic conditions (U) and the combination of crimes (V) that are most strongly correlated. It then looks for further pairs, uncorrelated with the previous ones. We computed all 7 possible pairs. The sign of a pair is arbitrary, so it was set to make a higher V mean more crime.

### Which pairs matter

| Pair | r | r² | Wilks' lambda | p-value | Redundancy of Y |
|---|---|---|---|---|---|
| 1 | 0.808 | 0.653 | 0.165 | < 0.001 | 39.3% |
| 2 | 0.640 | 0.410 | 0.477 | < 0.001 | 3.7% |
| 3 | 0.369 | 0.136 | 0.808 | < 0.001 | 0.7% |
| 4 | 0.229 | 0.052 | 0.936 | < 0.001 | 0.4% |
| 5 | 0.100 | 0.010 | 0.987 | 0.003 | < 0.1% |
| 6 | 0.048 | 0.002 | 0.997 | 0.282 | < 0.1% |
| 7 | 0.016 | < 0.001 | 1.000 | 0.466 | < 0.1% |

Each Wilks' test checks whether the current pair and all the following ones are zero. Redundancy of Y is the share of the variation in crime explained by the socioeconomic score of that pair.

The first five tests are significant, but in a large sample even very small correlations are. We therefore chose the pairs by the size of the correlation and by redundancy, not by p-value, and **we interpret only pairs 1 and 2**. Pair 3 is weak: it explains only 0.7% of the variation in crime. Pairs 4 and 5 are even weaker, and pairs 6 and 7 are not significant.

![Canonical correlations](plots/canonical_correlations.png)

The correlations drop quickly after the second pair. The narrow intervals of the first two pairs show that they are estimated precisely.

### Interpretation

![Canonical loadings](plots/canonical_loadings.png)

- **Pair 1, general disadvantage and general crime:** communities with few children living with two parents (-0.98), more poverty (0.81), lower income (-0.67) and higher unemployment (0.66) have higher rates of all seven crimes (loadings between 0.68 and 0.89).
- **Pair 2, dense and higher-income communities:** higher density (0.63) and income (0.55) go together with more auto theft (0.53) and robbery (0.41), but less larceny (-0.36).

![Canonical scores](plots/canonical_scores.png)

The points of pair 1 follow a clear upward trend, which flattens slightly at high disadvantage. Pair 2 is more spread out, and pair 3 shows only a weak trend. The colors show the violent crime level and only help to read the plot. They are not additional evidence, because violent crimes are already part of Y.

Over all pairs, socioeconomic conditions explain **44.2%** of the variation in crime, so more than half of it remains unexplained.

### Robustness

| Check | Pair 1 | Pair 2 |
|---|---|---|
| All communities | 0.808 | 0.640 |
| 95% bootstrap interval (1,000 resamples) | 0.794 to 0.824 | 0.615 to 0.670 |
| 5-fold cross-validation | 0.806 | 0.631 |
| Without the 65 multivariate outliers | 0.830 | 0.664 |
| Without the 25 communities with a population mismatch | 0.811 | 0.644 |

The results remain almost the same on data not used for fitting. Without outliers the correlations are slightly higher, so the association is not created by unusual communities.

## 6. How the two analyses complement each other

- **They describe the same main pattern.** EFA separates disadvantage and crime into two related themes, without being told which variables belong together. CCA receives the two groups in advance and measures the association between them.
- **Their correlations answer different questions.** The factors correlate at 0.515, while the first canonical correlation is 0.808. Factors are built to summarize what all 14 variables share, whereas CCA chooses its weights to make the correlation between X and Y as high as possible. A higher value is therefore expected in CCA, and the two numbers do not contradict each other.
- **Children living with two parents connect the two themes.** This variable loads on both factors (-0.73 and -0.55) and dominates the first canonical pair (-0.98).
- **CCA recovers what EFA leaves out.** Population density is poorly explained by the two factors (communality 0.18), but it has the highest socioeconomic loading in pair 2 (0.63).

## 7. Limitations

**Interpretation**

- Association is not causation. For example, the results do not show that family structure causes crime.
- The results describe communities, not individuals.
- The first socioeconomic score is almost the same as one variable, children living with two parents (-0.98). It should not be read as an equal mix of all conditions.
- The two factors overlap, and they explain population density poorly.

**Data**

- The data are old (1990 and 1995) and may not describe the present situation.
- Only reported crimes are included.
- Michigan and Illinois are completely missing after the incomplete rows were removed, and 59 of the 66 communities in Minnesota were lost. The results may not apply to these states.
- The crime rates use 1995 FBI population values, which differ from the census ones. In 27 communities, 25 of them in the final sample, the two differ more than 1.5 times, so their rates may be overstated or understated.
- The murder rate is zero in 45.3% of the communities, which no transformation can correct.

**Statistics**

- Multivariate normality is rejected, so p-values are approximate.
- Communities in the same state may not be fully independent, so p-values and bootstrap intervals may look more precise than they are.
- Bootstrap intervals of canonical correlations cannot show that a pair is zero, because the correlations are ordered and practically always positive. For the last pairs we rely on Wilks' tests.
- The relation in pair 1 is slightly curved, while CCA describes only linear relations.

## 8. Conclusion

Two related themes underlie the profiles of US communities: **socioeconomic disadvantage** and **crime**. Together they explain 61.4% of the variance of the 14 variables.

Socioeconomic conditions are **strongly associated** with crime: the first canonical correlation is 0.808 and remains stable in all robustness checks. The main pattern is that more disadvantaged communities have higher rates of all seven crimes. A second, smaller pattern links dense, higher-income communities with more auto theft and robbery. Even so, socioeconomic conditions explain 44.2% of the variation in crime, so other factors also matter.

## How to run

The project requires Python 3.12. The versions of scikit-learn starting with 1.8 do not work with `factor_analyzer`.

1. Install the packages:

   ```bash
   pip install pandas numpy scipy matplotlib "scikit-learn<1.8" factor_analyzer
   ```

2. Make sure that `crimedata.csv` is in the `data/` folder. It can be downloaded from the Kaggle link above.

3. Run the scripts in this order:

   ```bash
   python data_preparation.py
   python factor_analysis.py
   python cca.py
   ```

The plots are saved in `plots/`.

## References

- Kavitha (kkanda). *UCI Communities and Crime Unnormalized Data Set*. Kaggle. https://www.kaggle.com/datasets/kkanda/communities%20and%20crime%20unnormalized%20data%20set
- Redmond, M. (2009). *Communities and Crime Unnormalized* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC8X