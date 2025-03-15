# sub3

## 1. Descriptive Statistics

| Column                          | Count | Mean     | Std Dev  | Min   | 25%   | 50%   | 75%   | Max   |
|---------------------------------|-------|---------|---------|-------|-------|-------|-------|-------|
| **PP**                          | 398   | 12.89   | 28.99   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PS**                          | 405   | 9.26    | 26.70   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PVC**                         | 405   | 0.30    | 1.72    | 0.00  | 0.00  | 0.00  | 0.00  | 15.00 |
| **OTHER**                       | 405   | 8.40    | 25.49   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **Reaction temperature (℃)**    | 405   | 579.24  | 106.90  | 330   | 500   | 560   | 650   | 850   |
| **Liquid**                      | 404   | 55.10   | 28.54   | 3.45  | 30.49 | 53.15 | 83.42 | 100.0 |
| **Aromatics**                   | 405   | 20.51   | 25.36   | 0.00  | 1.30  | 10.40 | 29.44 | 99.20 |

**Missing Values**:
- PP: 7 missing
- Liquid: 1 missing
- Other columns: 0 missing

## 2. Reaction Temperature

**Histogram**  
- Temperatures range from about 330 °C up to 850 °C.  
- A large fraction of the runs cluster around 450–560 °C, with another cluster from ~600–650 °C.  
![Alt text](image-6.png)

**Boxplot**  
- Median temperature is around 560 °C.  
- The interquartile range (IQR) spans roughly 500–650 °C, consistent with typical pyrolysis windows.  
- Some runs reach higher temperatures (700–850 °C), but they’re comparatively fewer.
![Alt text](image-7.png)

**Interpretation**: Sub3 covers a fairly broad temperature range, similar to sub1, with heaviest coverage in the 500–650 °C window.

## 3. Catalyst Usage
![Alt text](image-8.png)
A bar chart of the “Catalyst” column:
- **No**: 256  
- **Yes**: 149  

Hence, about 37% are catalytic. If catalyst presence significantly changes yields (especially aromatics), you may want to separate or explicitly model the “Catalyst” effect.

## 4. Feed Composition
![Alt text](image-9.png)
Columns are **PP**, **PS**, **PVC**, **OTHER**.  
- We plotted a histogram of nonzero polymer fractions.  
- Similar to sub4, there’s a strong peak near 100% (indicating many single-polymer or single-material experiments).  
- There are also lower peaks in the 10–20% and 40–50% range, suggesting some multi-component blends.

Mean values:
- **PP** ~13%, **PS** ~9%, **PVC** very small (~0.3%), **OTHER** ~8%.  
- Many rows have 0% for a given polymer, so the distribution is somewhat “sparse.”  


## 5. Correlation Highlights
![Alt text](image-10.png)
Below is a snippet of the correlation matrix among numeric columns:

| Pair                              | Corr.   | Interpretation                                  |
|-----------------------------------|---------|-------------------------------------------------|
| **PS** – **Aromatics**            | +0.73   | Strong positive. PS feed strongly linked to aromatic production. |
| **Reaction temperature** – **Liquid** | -0.39   | Moderate negative; higher temp → lower liquid yield.            |
| **Liquid** – **Aromatics**        | +0.27   | Weak-to-moderate positive; more liquid often correlates with more aromatics. |
| **PP** – **PS**                   | -0.12   | Slightly negative correlation, typical since many runs are single polymer. |

Additional observations:
- **PVC** usage is modest (max 15%), so it’s not dominating yields.  
- **OTHER** has a mild positive correlation with PVC (+0.29), perhaps indicating a small subset of multi-component feeds that contain both.

**Implications**:
- Polystyrene feed content is a strong driver of aromatic yields (PS → potential ring structures).  
- Temperature strongly influences the liquid fraction (and presumably gas fraction if you had that column).  
- The catalytic effect might further shift these yields, so ensure “Catalyst” is included as a critical categorical feature in any model.


## 6. Overall Insights & Recommendations

1. **Coverage of Conditions**  
   - Reaction temperatures again are well-distributed around 500–650 °C, with lesser data at extremes (330 °C or 850 °C). Model predictions at those extremes may be less certain.  
   - Catalyst usage is substantial (149 runs), so you can compare catalytic vs. thermal processing within the same dataset.

2. **Feed Composition**  
   - Mostly single-polymer experiments with some variety. Polystyrene is especially noteworthy for high aromatic yields. PP and “OTHER” also appear, but pure PVC usage is quite limited.

3. **Product Yields**  
   - The **Liquid** fraction ranges ~3.45–100%. The average is ~55%.  
   - **Aromatics** average ~20.5% with a wide range (0–99%), strongly correlated with PS content.

4. **Potential Follow-Up**  
   - Investigate the direct effect of “Catalyst” on Aromatics formation, especially in PS-rich feeds.  
   - Consider including polynomial or interaction terms (e.g., Temperature × PS) in regression models to capture synergy.  

With these analyses, **sub3** emerges as a good resource for studying how polystyrene feed and catalytic conditions affect aromatic yields across a broad temperature window.