Below is the comprehensive analysis of **sub1**, following the same structure as sub1–sub3. This includes descriptive statistics, distributions of key variables, catalyst usage, feed composition distribution, and correlation insights.
## 1. Descriptive Statistics

| Column                          | Count | Mean     | Std Dev  | Min   | 25%   | 50%   | 75%   | Max   |
|---------------------------------|-------|---------|---------|-------|-------|-------|-------|-------|
| **PE**                          | 193   | 54.10   | 46.48   | 0.00  | 0.00  | 50.00 | 100.0 | 100.0 |
| **PP**                          | 193   | 17.57   | 34.14   | 0.00  | 0.00  | 0.00  | 20.00 | 100.0 |
| **PS**                          | 193   | 11.21   | 29.26   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PVC**                         | 193   | 0.54    | 2.41    | 0.00  | 0.00  | 0.00  | 0.00  | 15.00 |
| **OTHER**                       | 193   | 16.58   | 33.84   | 0.00  | 0.00  | 0.00  | 4.00  | 100.0 |
| **Reaction temperature (℃)**    | 193   | 604.18  | 123.18  | 330   | 500   | 600   | 705.5 | 850   |
| **Liquid**                      | 192   | 43.41   | 28.73   | 1.00  | 19.28 | 39.60 | 68.13 | 100.0 |
| **BTX**                         | 193   | 7.82    | 10.07   | 0.00  | 0.44  | 3.80  | 11.10 | 44.50 |
| **Styrene**                     | 193   | 8.99    | 20.64   | 0.00  | 0.00  | 0.00  | 1.36  | 81.21 |

**Missing values**:  
- **Liquid** has 1 missing value (192 count vs. 193 for others).  

---

## 2. Reaction Temperature
![Alt text](image-17.png)
**Histogram**:
- Ranges from **330 °C** to **850 °C**.
- There’s a strong cluster around 470–520 °C, plus another cluster around 650–750 °C.

![Alt text](image-18.png)
**Boxplot**:
- Median is **600 °C**, with an interquartile range roughly 500–705 °C.
- A few outliers at the very low end (330 °C) and high end (850 °C).

This distribution is similar in shape to sub1–sub3, with a strong central region in the 500–700 °C zone, plus some extremes.


## 3. Catalyst Usage
![Alt text](image-19.png)
- **No**: 171
- **Yes**: 22

Hence, only ~11% of the data includes a catalyst, a smaller proportion compared to the other subsets. If you’re studying catalytic vs. non-catalytic patterns, there will be fewer catalytic runs in sub1.

---

## 4. Feed Composition

Columns: **PE, PP, PS, PVC, OTHER**  
- The mean PE is 54%, PP is 17.6%, and PS is 11.2%. The “OTHER” category averages 16.6%.  
- Many rows again have a single dominant polymer at 100%.  
- The maximum PVC is 15%, suggesting limited experiments with PVC included.

![Alt text](image-20.png)
**Histogram of Nonzero Feed Fractions**:
- Strong peak at **100%** indicates many pure single-polymer runs (especially PE).  
- Some distribution in the 10–40% range suggests partial blends of other polymers.

---

## 5. Product Yields: Liquid, BTX, Styrene

In sub4, the product yields of interest (beyond total Liquid) include:
- **BTX** (Benzene–Toluene–Xylene range)
- **Styrene**

From the descriptive stats:
- **Liquid** mean ~43%, with a max of 100%.  
- **BTX** averages ~7.82%, max ~44.50%.  
- **Styrene** averages ~8.99%, max ~81.21%.

---

## 6. Correlation Highlights

![Alt text](image-21.png)

The correlation matrix reveals:

1. **PS** – **Styrene** = +0.83  
   - Very strong positive. Polystyrene feed correlates with styrene yield, consistent with typical pyrolysis pathways of PS → Styrene monomer.

2. **Reaction temperature** – **Liquid** = -0.49  
   - Moderately strong negative. Higher temperature tends to reduce total liquid yield.

3. **Liquid** – **Styrene** = +0.64  
   - Suggests that in runs with higher total liquid, a larger fraction can be styrene (especially if PS feed is present).

4. **BTX**  
   - Moderate correlation with **PVC** (+0.20), possibly indicating certain feed conditions leading to aromatic ring formation beyond styrene.  
   - Very weak correlations otherwise.

5. **Feed Correlations**  
   - Standard negative pairwise correlations among (PE, PP, PS, etc.) reflect single-polymer runs dominating.  
   - “OTHER” has mild positive correlation with PVC (+0.28).


## 7. Overall Insights & Recommendations

1. **Temperature**  
   - Remains a key factor; higher temperatures typically reduce liquid yield. Investigate its effect on BTX vs. styrene specifically.  

2. **Catalyst**  
   - Only about 11% of runs use a catalyst. If catalytic effects on styrene or BTX are of interest, you have a smaller subset.  

3. **PS → Styrene** Relationship  
   - This is a standout correlation (+0.83). If your model aims to predict styrene yield, polystyrene feed fraction is crucial.  

4. **Coverage**  
   - The feed composition still features many pure runs. Complex multi-component feeds are less common.  
   - Temperature coverage is broad but heaviest in 500–700 °C.  
   - The data’s sparseness in catalyst usage and at temperature extremes may limit model generalization there.

5. **Modeling**  
   - Consider including a (PS × Temperature) interaction to capture synergy in styrene formation.  
   - For BTX predictions, also incorporate feed details and ensure catalyst presence is handled—some catalysts favor ring formations but the data is limited.

With sub4, you have a clear view of styrene and BTX production from various polymers (particularly PS). This smaller subset with fewer catalyst runs suggests it’s more of a primarily thermal dataset for analyzing how polystyrene decomposes into styrene and how feed composition influences BTX yields.