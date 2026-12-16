# Stage 04b: Exploratory AD vs Normal region ranking

[Region-level aggregate scores](ad_vs_normal_region_ranking.csv), derived from the author's `region_ad_shift.csv` and checked against `mask_name.csv`. The analysis uses the AD and Normal groups in the SupCon training pool and frozen epoch-500 encoders. Region 91 (`Whle_CER`) is excluded before ranking, leaving 90 regions: 16 physician-designated AD priority regions and 74 other regions. Scores are unadjusted for region size.

For each region, the encoder embeds the scans before and after replacing that region. The primary score is the **drop in AD vs Normal cosine silhouette** after replacement: clipped Z-score uses zero as the normative reference and SPECT uses an age-matched normative mean. The non-deep-learning comparison uses Cohen's d (AD minus Normal) on the mean Z-score of each region.

| Score used to rank regions | Priority regions in the first 16 | Mean rank of priority regions | Region-ranking AUROC |
| --- | ---: | ---: | ---: |
| Clipped Z-score, zero-fill silhouette drop | 8/16 | 23.125 | 0.802 |
| SPECT, normative-fill silhouette drop | 8/16 | 35.125 | 0.640 |
| Regional mean Z-score, Cohen's d | 4/16 | 33.938 | 0.656 |

Rank is descending by score, with region ID used to break ties for the top-16 count. Ranking AUROC is the fraction of all priority-vs-other region pairs in which the priority region has the higher score, with half credit for ties. SPECT and Z-score have the same top-16 hit count here; Z-score priority regions tend to rank higher across the full list. This comparison is exploratory and does not measure patient-level classification, independent clinical validation, or causality. MCI analyses, size adjustment, and the original 91-region comparison are outside this snapshot.
