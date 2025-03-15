Below is a **consolidated overview** of the four datasets (**sub1**, **sub2**, **sub3**, **sub4**) based on the exploratory data analyses performed. This summary highlights the commonalities and differences in feed composition, reaction temperature coverage, catalyst usage, and product yields, as well as key correlations and modeling considerations.

## 1. Dataset Dimensions & Key Variables

1. **sub1**  
   - **Samples**: 658  
   - **Feed Polymers**: PE, PP, PS, PVC, OTHER  
   - **Products**: Liquid, Gas, Solid  
   - **Temperature Range**: 330–850 ℃  
   - **Catalyst**: ~24% (Yes)  

2. **sub2**  
   - **Samples**: 203  
   - **Feed Polymers**: PE, PP, PS, PVC, OTHER  
   - **Products**: Liquid plus sub-fractions (Gasoline C5–C12, Diesel C13–C20, Wax >C21)  
   - **Temperature Range**: 350–850 ℃  
   - **Catalyst**: ~30% (Yes)

3. **sub3**  
   - **Samples**: 405  
   - **Feed Polymers**: PP, PS, PVC, OTHER  
   - **Products**: Liquid, Aromatics  
   - **Temperature Range**: 330–850 ℃  
   - **Catalyst**: ~37% (Yes)

4. **sub4**  
   - **Samples**: 193  
   - **Feed Polymers**: PE, PP, PS, PVC, OTHER  
   - **Products**: Liquid, BTX, Styrene  
   - **Temperature Range**: 330–850 ℃  
   - **Catalyst**: ~11% (Yes)

All four cover broadly similar temperature windows (generally 330–850 ℃), though each dataset has specific product definitions (e.g., sub2 has detailed liquid fractions, sub3 has “Aromatics,” sub4 reports “BTX” and “Styrene”).

## 2. Reaction Temperature Coverage

Each dataset clusters heavily in the **500–650 ℃** range, with some runs at lower (~330–400 ℃) and higher (700–850 ℃) extremes.  
- **Median Temperatures**: Typically ~550–600 ℃ in all.  
- If you plan to model pyrolysis or catalytic cracking behavior over the entire 330–850 ℃ range, note that data at the extremes (e.g., 330 ℃ or 850 ℃) are sparser.  
- As temperature increases, most datasets show strong evidence of shifting yields: **more gas or lighter liquids**; less heavy liquid or wax fraction.


## 3. Catalyst Usage

- **sub1**: 24% catalyst  
- **sub2**: 30% catalyst  
- **sub3**: 37% catalyst  
- **sub4**: 11% catalyst  

All four contain both thermal (no catalyst) and catalytic runs, though sub4 has notably fewer catalyst data points. If catalysts significantly alter reaction pathways (e.g., more aromatics, less wax), you may want separate models or a strong categorical feature indicating catalyst presence.


## 4. Feed Composition Patterns

Across all four datasets, the feed columns **(PE, PP, PS, PVC, OTHER)** frequently show:
1. **Many single-polymer feeds** (i.e., one column at 100%, the rest at 0%).  
2. A smaller subset of mixed feeds (e.g., partial percentages of multiple polymers).  

- **PE Dominance**: sub1 and sub2 have high mean PE (>60–78%), reflecting many 100% PE runs.  
- **PS Influence**: sub3 and sub4 specifically capture polystyrene-related yields (Aromatics, Styrene).  
- **PVC** usage is usually modest (max 15%), so it’s present but not a major fraction in most runs.  
- **OTHER** can range up to 100% but is typically 0% for most rows, except a handful of experiments that focus on alternative or blended materials.

This implies coverage is best for single-polymer feeds. If your experiments or models need robust predictions for complex multi-component feeds (e.g., 30% PE/20% PS/50% PP), you’ll have fewer data points in that space.

## 5. Product Yields & Special Fractions

Each dataset tracks **Liquid** yield plus different byproducts:

1. **sub1**: Liquid, Gas, Solid  
   - Strong negative correlation between Liquid and Gas (-0.81), typical of pyrolysis trade-offs.  
   - Solid has weaker correlations, suggesting specific feed or catalyst conditions might drive residue formation.

2. **sub2**: Liquid, Gasoline (C5–C12), Diesel (C13–C20), Wax (>C21)  
   - Temperature negatively correlates with total Liquid (-0.68), Diesel, and Wax.  
   - Higher temperature → Lighter products or more gas (not directly shown here but inferred).  
   - Diesel and Wax strongly link with total Liquid, indicating heavier liquid fractions often come together.

3. **sub3**: Liquid, Aromatics  
   - Polystyrene content (PS) strongly correlates with Aromatics (+0.73).  
   - Temperature also inversely correlates with Liquid yield (-0.39).

4. **sub4**: Liquid, BTX, Styrene  
   - PS and Styrene yield are tightly correlated (+0.83).  
   - Reaction temperature negatively correlates with total Liquid (-0.49) but less so with BTX or Styrene.  
   - Some synergy suggests higher liquid yields often coincide with styrene formation in PS-rich feeds.

## 6. Correlations & Modeling Considerations

1. **Strong Temperature Influence**  
   - In all datasets, **Liquid yield** typically declines as temperature rises, while lighter fractions or gas production often increase.  
   - Consider interaction terms in modeling (e.g., Temperature × Feed Composition).

2. **Catalyst Presence**  
   - Yields often shift with catalysts, but the fraction of catalyst runs varies.  
   - If your goal is to compare catalytic vs. thermal cracking, treat “Catalyst” as a categorical feature or partition the dataset.

3. **Polymer-Specific Products**  
   - **PS → Aromatics/Styrene** stands out (sub3, sub4).  
   - **PE** often yields broader fractions and can produce wax at moderate temperatures (sub2).  
   - **PVC** is minor but could affect product composition (potentially more chlorinated side reactions, though not explicitly tracked).

4. **Data Sparsity at Extremes**  
   - Very high or low temperatures, large feed blends, or catalytic runs in sub4 are less represented.  
   - Extrapolations in those regions may be risky without additional data.

## 7. Overall Insights

- **Temperature Range**: 330–850 ℃ is common across all sets, with strong coverage around 500–650 ℃.  
- **Catalyst**: Each dataset includes both thermal and catalytic runs, but proportions differ (sub4 has the fewest catalytic experiments).  
- **Feed Composition**: Large proportion of single-polymer (100%) runs, with PE or PS frequently dominant. Mixed feeds exist but in smaller numbers.  
- **Product Distributions**:  
  - **Liquid** typically 40–60% average in sub1, sub2, sub3; sub4 has a slightly lower average (~43%).  
  - Gas (sub1), Diesel/Wax (sub2), Aromatics (sub3), BTX/Styrene (sub4) all show characteristic correlations with feed type and temperature.  

For **ensemble modeling** across the four datasets, keep in mind:

- Each set has unique product definitions (e.g., sub2 subdivides Liquid, sub3 uses “Aromatics,” sub4 uses “BTX” and “Styrene”).  
- If you combine or compare them, you’ll need consistent feature engineering (handle missing product columns carefully, unify temperature and catalyst indicators, etc.).

In summary, these four datasets collectively provide a broad experimental base for pyrolysis/catalytic cracking across multiple polymers (PE, PP, PS, PVC, OTHER), covering a wide temperature range and various yield definitions. They strongly confirm temperature and feed composition as the primary drivers of product distribution, with catalyst effects observed in a minority subset of runs. This foundational analysis sets the stage for multi-dataset modeling, highlighting likely predictive features (e.g., temperature, polymer fractions, catalyst presence) and key yield trade-offs (e.g., Liquid vs. Gas, Diesel/Wax vs. Gasoline, PS → Styrene/Aromatics).