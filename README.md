# MendelianRandomizationEngine

**Two-Sample Mendelian Randomization for Causal Inference**

A pure-Python pipeline for Mendelian randomization analysis including IVW, MR-Egger, weighted median, and MR-PRESSO.

## Features
- IVW (inverse-variance weighted) MR estimator
- MR-Egger regression (pleiotropy-robust, intercept test)
- Weighted median estimator
- MR-PRESSO outlier detection
- Steiger filtering (directionality test)

## Results
- 30 exposure-outcome pairs, 20-100 IVs per pair
- IVW significant (p<0.05): 28/30
- Pleiotropy detected: 1/30
- IVW-Egger correlation: r=0.9996
- Mean Steiger fraction: 0.991

## Usage
```bash
pip install numpy scipy matplotlib
python mendelian_randomization_engine.py
```

## Tags
`mendelian-randomization` `instrumental-variable` `two-sample-mr` `pleiotropy` `causal-inference` `gwas`
