# Colorectal Cancer Biomarker Discovery Using LC-MS Metabolomics and Machine Learning

Pipeline for **biomarker discovery** in colorectal cancer (CRC) using targeted serum LC-MS metabolomics: multivariate statistics, metabolite selection, pathway enrichment, and machine-learning classification, with an interactive dashboard.

---
## Live Dashboard
[![View Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-green?logo=streamlit)](https://tadiwos-crc-metabolomics-dashboard.streamlit.app/)

---
## Objectives

- Identify metabolic signatures that distinguish CRC from polyp and healthy groups.
- Interpret the selected metabolites biologically with pathway enrichment (MetaboAnalyst 6.0, KEGG).
- Build machine-learning models to evaluate how well the selected metabolites predict group membership.

---

## Data source
Public dataset: Metabolomics Workbench study [ST000284](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST000284), targeted serum LC-MS profiling of CRC patients, polyp patients, and healthy controls.
Original study: Zhu J, Djukovic D, Deng L, Gu H, Himmati F, Chiorean EG, Raftery D. *Colorectal cancer detection using targeted serum metabolic profiling.* J Proteome Res 2014; 13(9): 4120–4130. https://doi.org/10.1021/pr500494u. 
This repository is an independent re-analysis of the public data.

---

## Workflow Overview

```mermaid
graph TD
  A[Data Import &<br>Preprocessing] --> B[PCA &<br>PLS-DA]
  B --> C["Statistical Analysis<br>(VIP & t-test)"]
  C --> D["Metabolite Selection<br>(VIP > 1 & FDR < 0.05)"]
  D --> E["Visualization<br>(Volcano, Heatmap)"]
  D --> F["Pathway Enrichment<br>(KEGG & Disease Signatures)"]
  D --> G["Network Analysis"]
  D --> H["Machine Learning<br>Models"]
```


## Key findings
**Group separation (PLS-DA, ROC AUC)**
- PCA showed minimal separation; PLS-DA separated CRC from the other groups.
- CRC vs polyp AUC 0.855; CRC vs healthy 0.844; healthy vs polyp 0.523; three-class AUC ≈ 0.713.
- Permutation tests (n = 1000) were significant for the PLS-DA models (p < 0.001).

**Selected metabolites** (VIP > 1 and FDR < 0.05)
- CRC vs healthy: 15; CRC vs polyp: 22. Shared: methionine, L-aspartic acid, lysine, glutamine, histidine, hippuric acid.

**Enrichment**
- CRC ranked first among disease signatures in both comparisons (7 of 54 and 10 of 54 known CRC metabolites detected).
- Top KEGG pathways (CRC vs polyp): alanine, aspartate and glutamate metabolism; arginine biosynthesis. Also histidine, butanoate, and nitrogen metabolism.

**Machine learning** (Feature selection was performed within the training folds only (leak-free); the original panels from the all-sample analysis are used for interpretation, not for performance.)
| Comparison | n | Original test ROC AUC* | Leak-free single split | Leak-free repeated 5-fold CV ROC AUC | CV accuracy |
|---|---|---|---|---|---|
| CRC vs healthy | 158 | 0.923 | 0.818 | 0.806 ± 0.070 | 0.736 ± 0.058 |
| CRC vs polyp | 142 | 0.865 | 0.837 | 0.803 ± 0.081 | 0.740 ± 0.061 |

*The original analysis chose metabolite panels on all samples before the train/test split, which inflates test performance (optimistic). The leak-free columns repeat the whole feature selection (in-fold filter, then RFE) inside each training fold.


## Limitations
- One public dataset and no independent validation cohort, so the results are exploratory and not clinical.
- Original test AUCs (0.923 and 0.865) were optimistic because of feature selection on all samples. With selection inside each fold, ROC AUC is about 0.80–0.81 (SD ≈ 0.07–0.08).
- Healthy vs polyp showed no separation (AUC 0.523).
  
## Reproduce
```bash
git clone https://github.com/tadiwosgetachew/Metabolomics.git
pip install -r requirements.txt 
streamlit run dashboard.py
```
Analysis notebooks are in `notebook/`; outputs are in `results/`.

### Summary
- A CRC-associated metabolic signature separates CRC from both healthy and polyp samples in this dataset (PLS-DA and RFE-based classifiers).
- Healthy and polyp samples were not separable (ROC AUC 0.523).
- The selected metabolites are enriched in amino acid and nitrogen metabolism, consistent with reported CRC metabolic changes.

## Conclusion

This project demonstrates an end-to-end biomarker discovery workflow that combines multivariate statistics, pathway enrichment, and machine learning on targeted serum LC-MS data. In this public dataset, a panel of metabolites distinguished colorectal cancer from both polyp and healthy samples.

These results are exploratory: they come from a single cohort without external validation, and cross-validated accuracy (about 74%) performance fell from AUC 0.87–0.92 to about 0.80 once feature selection was moved inside cross-validation. They motivate validation in independent cohorts before any claim about diagnostic or early-detection use.

## Future work
Independent validation; multi-omics integration; clinical covariates (age, sex, BMI, smoking, alcohol); SHAP-based interpretation; comparison with XGBoost, SVM, and regularized logistic regression.

## References
Metabolomics Workbench ST000284 · MetaboAnalyst 6.0 · KEGG

## License and author
MIT License. Tadiwos Getachew Asrat, PhD · [LinkedIn](https://www.linkedin.com/in/tadiwosgetachew/) · [ORCID](https://orcid.org/0009-0006-8447-196X)
