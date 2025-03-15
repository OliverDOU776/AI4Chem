# sub4

## 1. Descriptive Statistics

| Column                          | Count | Mean     | Std Dev   | Min   | 25%   | 50%   | 75%   | Max   |
|---------------------------------|-------|---------|----------|-------|-------|-------|-------|-------|
| **PE**                          | 658   | 60.04   | 45.09    | 0.00  | 0.00  | 100.0 | 100.0 | 100.0 |
| **PP**                          | 658   | 17.35   | 33.41    | 0.00  | 0.00  | 0.00  | 19.25 | 100.0 |
| **PS**                          | 657   | 9.68    | 26.82    | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PVC**                         | 658   | 0.56    | 5.70     | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **OTHER**                       | 658   | 12.38   | 31.26    | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **Reaction temperature (℃)**    | 658   | 553.56  | 121.24   | 330   | 450   | 510   | 650   | 850   |
| **Liquid**                      | 658   | 59.81   | 30.48    | 0.00  | 35.00 | 64.45 | 88.38 | 104.0 |
| **Gas**                         | 657   | 31.02   | 27.51    | 0.00  | 5.14  | 24.00 | 51.20 | 93.60 |
| **Solid**                       | 657   | 8.42    | 17.88    | 0.00  | 0.00  | 1.16  | 6.90  | 94.20 |

**Note**: There are very few missing values (1 missing in PS, Gas, and Solid each).

## 2. Reaction Temperature Distribution
![Alt text](image-2.png)

![Alt text](image-1.png)

1. **Histogram**: The distribution is spread from ~330 °C to ~850 °C, but there appear to be notable clusters around 450–500 °C and 510–550 °C.  
2. **Boxplot**: The median is around 510 °C, with 50% of data between ~450 °C and ~650 °C. A handful of higher-temperature runs reach up to 850 °C.

This suggests the dataset does capture a broad range of temperatures, though the largest portion is in the 450–650 °C region.


## 3. Catalyst Usage
![Alt text](image-3.png)
A simple bar chart shows:
- **No**: 497 rows
- **Yes**: 161 rows

Hence, roughly 24% of sub4 experiments used a catalyst. Depending on your modeling goals, you may want to look at these subsets separately, because catalyst presence often shifts the product yield distribution.

## 4. Feed Composition
![Alt text](image-4.png)
We plotted a histogram of **nonzero** polymer fractions (PE, PP, PS, PVC, OTHER):

- A large peak at **100%**, confirming many single-polymer experiments.  
- Some smaller peaks below 20% or around 40–50%, indicating certain mixture compositions.  

This implies sub4 strongly features pure (100%) feeds, especially PE (given the high average of 60%) and some PP or blends with “OTHER.” The presence of many pure feed runs can provide strong baseline data for each polymer type but might limit coverage for complex multi-component blends.

## 5. Correlation Analysis

A heatmap of the numeric columns confirms the following:
![Alt text](image-5.png)

1. **Reaction Temperature**  
   - Correlates **positively** with **Gas** (+0.61) and **negatively** with **Liquid** (-0.56).  
     - Higher temperature → More Gas, Less Liquid.  
   - Very weak correlation with **Solid** (-0.01), so temperature doesn’t strongly dictate solid yields here.

2. **Liquid vs. Gas**  
   - Correlation = **-0.81** (strong negative).  
   - Typically, as Liquid yield increases, Gas yield decreases, consistent with thermochemical cracking trends.

3. **Polymer Feeds** (PE, PP, PS, PVC, OTHER)  
   - Each feed type is often **negatively** correlated with the others, because many experiments are single-polymer feeds (one column at 100%, others at 0%).  
   - PE and PP have a moderate negative correlation (-0.53).  
   - PVC has very low usage, so correlations with it are weaker (e.g., -0.10 with PE).

4. **Solid Yields**  
   - Weak correlations with most variables, though there is a moderate negative correlation with Liquid (-0.44). This might suggest experiments with higher solid residue typically produce somewhat less liquid.


## 6. Insights & Recommendations

1. **Coverage of Operating Conditions**:  
   - Temperature coverage is decent across 330–850 °C, but the distribution is heaviest around 450–650 °C. If you plan to extrapolate beyond 650 °C or near 330 °C, data are sparser, so the model may be less certain there.

2. **Catalyst vs. Non-Catalyst**:  
   - Since only ~24% are catalyst-assisted, you might consider a separate model or at least carefully weigh the feature “Catalyst” in your model input. There may be systematic yield differences.

3. **Feed Composition**:  
   - sub4 heavily features pure PE runs (as indicated by the mean of 60% PE and the large 100% peak). PP, PS, and “OTHER” are also present but often in single-polymer form. Mixtures do exist, but coverage for multi-component feeds might be relatively thinner.

4. **Product Yield Behavior**:
   - Strong “Liquid–Gas” trade-off: Liquid yields are highest at lower temperatures, while Gas yields spike at higher temperatures. Solid yields do not appear strongly temperature-driven, so further analysis could reveal other influences (e.g., particular catalyst or feed composition).

5. **Potential Modeling Approach**:  
   - Consider interaction terms like `(Temperature * Catalyst)` or `(Temperature * %PS)`, etc., if modeling yields.  
   - If you plan to predict Gas or Liquid yields, note their strong negative correlation: a multi-output model may need to capture the trade-offs among product phases.


### Conclusion

**sub4** provides a substantial dataset of 658 rows covering a broad temperature range, heavily dominated by single-polymer runs (particularly 100% PE). Catalyst usage is present but less common (~24%). Temperature strongly drives the Liquid vs. Gas trade-off, while the Solid fraction is less temperature-dependent. This analysis sets the stage for building targeted regression or classification models, possibly with separate strategies for catalyst vs. non-catalyst runs.