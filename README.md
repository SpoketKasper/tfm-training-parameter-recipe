## Overview

Comparison of two methods for fitting log-linear hyperparameter prescriptions, applied to the 7 hyperparameters in [Hog et al.'s (2026)](https://github.com/JohannesHog/tfm-scaling-laws) tabular foundation model scaling-law runs. The methods are fit on datapoints up to $10^{15}$ FLOPs, and evaluated on held-out datapoints above $10^{15}$ and up to $10^{17}$ FLOPs.

The reference method, which is used by Hog et al., is Approach 1 from [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556). It extracts the compute-optimal lower envelope (Pareto frontier), and fits an independent log-linear line to each hyperparameter. We call it the **envelope** method.

Our proposed method, which we call the **TabPFN distillation** method, fits TabPFN-3.5 once on all datapoints up to $10^{15}$ FLOPs. A line is then placed to have the lowest path integral of the (squared positive) smoothed loss-surface that TabPFN predicts. More precisely, TabPFN is fit to the detrended loss surface, where the power-law loss-fit has been subtracted, and only predicts onto a grid of parameter values. The grid is linearly interpolated. The line integral is a Monte-Carlo integral over a Gaussian-tube, where the spread decides how smoothed out the interpolation is. 

The methods are compared using the average excess loss of the $k=5$ runs with hyperparameters closest to their prescriptions, over the best run at each budget. We find that the proposed method provides prescriptions with an average regret of 0.0085 compared to 0.1269 for the reference method, an order of magnitude smaller.

| Method \ FLOP budget | 1.78e15 | 3.16e15 | 5.62e15 | 1.00e16 | 1.78e16 | 3.16e16 | 5.62e16 | 1.00e17 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Envelope | +0.0239 | +0.1816 | +0.3781 | +0.1839 | +0.1857 | +0.0141 | +0.0298 | +0.0183 |
| TabPFN-distilled | +0.0159 | +0.0074 | +0.0038 | +0.0069 | +0.0105 | +0.0077 | +0.0107 | +0.0052 |

## How to run

Setup:
```bash
pip install -e .
cp .env.example .env   
# add your Prior Labs API key to the .env
python main.py
```

## Files

- `data.py`: Downloads, verifies, deduplicates, and splits Hog et al.'s scaling runs from Figshare.
- `methods.py`: The prescription methods.
- `metrics.py`: Evaluation metrics for the held-out points between $10^{15}$ and $10^{17}$.
- `presentation.py`: Formats evaluations into a table and plots the prescriptions.
- `main.py`: Runs everything.
