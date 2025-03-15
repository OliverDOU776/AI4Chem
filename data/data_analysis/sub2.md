# sub2

Below is a **step-by-step** analysis of **sub2**, similar to the previous datasets. We cover descriptive statistics, temperature distributions, catalyst usage, feed composition, product yields, and correlations.


## 1. Descriptive Statistics

| Column                                    | Count | Mean     | Std Dev  | Min   | 25%   | 50%   | 75%   | Max   |
|-------------------------------------------|-------|---------|---------|-------|-------|-------|-------|-------|
| **PE**                                    | 203   | 78.70   | 39.29   | 0.00  | 100.0 | 100.0 | 100.0 | 100.0 |
| **PP**                                    | 203   | 11.74   | 30.09   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PS**                                    | 203   | 5.70    | 20.85   | 0.00  | 0.00  | 0.00  | 0.00  | 100.0 |
| **PVC**                                   | 203   | 0.51    | 2.33    | 0.00  | 0.00  | 0.00  | 0.00  | 15.00 |
| **OTHER**                                 | 203   | 3.34    | 15.46   | 0.00  | 0.00  | 0.00  | 0.00  | 90.00 |
| **Reaction temperature (℃)**             | 203   | 591.78  | 106.83  | 350   | 500   | 600   | 650   | 850   |
| **Liquid**                                | 203   | 62.07   | 29.89   | 3.45  | 34.35 | 65.30 | 91.01 | 100.0 |
| **Gasoline range hydrocarbons (C5-C12)**  | 203   | 26.89   | 18.37   | 0.00  | 13.40 | 26.10 | 37.26 | 83.07 |
| **Diesel range hydrocarbons (C13-C20)**   | 203   | 12.17   | 12.70   | 0.00  | 0.80  | 6.40  | 21.80 | 47.88 |
| **Wax (>C21)**                            | 203   | 22.84   | 27.43   | 0.00  | 0.00  | 8.18  | 46.70 | 92.00 |

No missing values are present in sub2.


## 2. Reaction Temperature
![Alt text](image-11.png)
1. **Histogram**:  
   - Temperatures range from **350 °C** to **850 °C**, with clusters near 480–520 °C and 600–650 °C. 

![Alt text](image-12.png)
2. **Boxplot**:  
   - The median temperature is ~600 °C, with an interquartile range from about 500 °C to 650 °C.  
   - There are outliers near the extremes (350 °C and 850 °C), but only a handful of points there.

**Interpretation**: sub2 covers a wide range of pyrolysis temperatures, with heavier coverage around ~500–650 °C. This is typical for thermal/catalytic cracking experiments.



## 3. Catalyst Usage

- **No**: 141  
- **Yes**: 62  
![Alt text](image-13.png)
Hence, about 30% of experiments use a catalyst, somewhat similar to sub1/sub3 in terms of the proportion of catalytic runs.


## 4. Feed Composition

Columns: **PE, PP, PS, PVC, OTHER**  
- The **mean** PE is 78.70%, implying many experiments used pure polyethylene or predominantly PE feeds (25th, 50th, 75th percentiles all at 100% suggest a large chunk of 100% PE runs).  
- Some experiments have PP or PS at 100% instead, but less frequently.  
- PVC is fairly small (max 15%).  
- “OTHER” can be as high as 90%, but that’s less common.

**Histogram of Nonzero Feed Fractions**:  
![Alt text](image-16.png)
- A very large peak at **100%**, confirming the dominance of single-polymer tests (mostly PE).  
- Smaller peaks below 20–30% indicate a few blended feeds.


## 5. Product Yields: Gasoline, Diesel, Wax, Liquid

In addition to the overall **Liquid** yield, sub2 further breaks down that liquid into:
- **Gasoline range hydrocarbons (C5–C12)**
- **Diesel range hydrocarbons (C13–C20)**
- **Wax (>C21)**

These can help identify how the liquid fraction is distributed across lighter, mid-range, and heavier products.

**Descriptive**:
- Gasoline average ~27%, Diesel ~12%, Wax ~23%.  
- Maximum wax is 92%, indicating some runs favored heavy fractions, while others produced light fractions (gasoline or diesel).



## 6. Correlation Highlights
![Alt text](image-15.png)
A quick look at the correlation matrix reveals:

1. **Reaction temperature (℃)**  
   - Strong **negative** correlations with **Liquid** (-0.68), **Wax** (-0.46), and **Diesel** (-0.36).  
     - Higher temperature → less waxy and diesel-range products, presumably due to more cracking into lighter fractions or gas.  
   - Slight negative correlation with **Gasoline** (-0.16), suggesting mild decrease in that range at higher temperatures.

2. **Liquid**  
   - Positively correlated with **Diesel** (+0.70) and **Wax** (+0.68).  
     - So runs with high total Liquid also often have higher fractions of Diesel and Wax.  
   - Slight positive correlation with **PS** (+0.21) and **PP** (+0.18), but negative with **PE** (-0.21).

3. **Gasoline range hydrocarbons (C5-C12)**  
   - Strong positive correlation with **PS** (+0.57).  
     - Polystyrene feeds can yield more gasoline-range aromatics, although it depends on temperature and reaction severity.  
   - Negative correlation with **Wax** (-0.58), meaning heavier wax is less likely when more gasoline is formed.

4. **Feed Polymers**  
   - **PE** shows moderate to strong negative correlations with **PP** (-0.69), **PS** (-0.52), consistent with many single-polymer runs.  
   - **PVC** is positively correlated with “OTHER” (+0.76), indicating that in some runs, these two are combined.


## 7. Overall Insights & Recommendations

1. **Temperature**  
   - Key driver of product distribution. Higher temperatures reduce overall liquid yield (especially diesel & wax) and shift products toward lighter fractions or possibly more gas (not directly shown in sub2 but inferred by the negative correlation with heavier products).

2. **Catalyst**  
   - 30% usage. If catalyst presence is critical for certain product distributions (like more gasoline or less wax), examine that subset or model “Catalyst” as a critical categorical feature.

3. **Feed Composition**  
   - Primarily PE-based runs, though there are some 100% PP or PS runs, as well as smaller subsets with OTHER/PVC.  
   - If you want to generalize to multi-component feeds, note the relatively limited coverage for PVC or large “OTHER” fractions.

4. **Product Fractions**  
   - Diesel and Wax show strong correlation with total Liquid, while Gasoline fraction is slightly independent (but positively correlated with PS feed).

5. **Modeling Suggestions**  
   - If predicting sub-fractions like Diesel or Wax, incorporate the strong temperature dependence.  
   - Check for synergy between catalyst usage and temperature on wax/diesel yields.

By highlighting these points, sub2 stands out for giving more detail on **liquid fraction** breakdown and further clarifies how temperature and feed composition impact gasoline, diesel, and wax yields.