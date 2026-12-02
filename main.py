"""Fit, evaluate, and plot Envelope vs. TabPFN-distilled hyperparameter prescriptions.

Usage:
    cp .env.example .env   # add your TABPFN_TOKEN
    python main.py
"""
from data import load_data
from methods import EnvelopeLines, TabPFNDistilledLines
from metrics import evaluate
from presentation import plot_prescriptions, print_summary


def main() -> None:
    all_df, fit_df, held_df = load_data()
    methods = {
        "Envelope": EnvelopeLines().fit(fit_df),
        "TabPFN-distilled": TabPFNDistilledLines().fit(fit_df),
    }
    results = evaluate(held_df, methods)
    print_summary(held_df, methods, results)
    plot_prescriptions(all_df, fit_df, held_df, methods["Envelope"], methods["TabPFN-distilled"])


if __name__ == "__main__":
    main()
