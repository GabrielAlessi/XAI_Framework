"""
shap_explainer.py
─────────────────
Módulo SHAP do XAI Framework.
Suporta TreeExplainer (tree-based) e KernelExplainer (qualquer modelo).

Autor: Gabriel Alessi Naumann
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


class SHAPExplainer:
    """
    Módulo de explicabilidade via SHAP.
    Suporta TreeExplainer (tree-based) e KernelExplainer (qualquer modelo).
    """

    def __init__(self, model, X_background: pd.DataFrame, model_type: str = 'tree'):
        self.model        = model
        self.X_background = X_background
        self.model_type   = model_type
        self.shap_values  = None
        self.explainer    = None
        self._fit()

    def _fit(self):
        if self.model_type == 'tree':
            self.explainer = shap.TreeExplainer(self.model)
        else:
            background = shap.sample(self.X_background, 100)
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, background)

    def compute(self, X: pd.DataFrame):
        self.shap_values = self.explainer(X)
        self.X_explained = X
        return self

    def plot_summary(self, plot_type: str = 'dot', max_display: int = 15):
        plt.figure(figsize=(10, 7))
        shap.summary_plot(self.shap_values, self.X_explained,
                          plot_type=plot_type, max_display=max_display, show=False)
        plt.tight_layout()
        plt.show()

    def plot_waterfall(self, idx: int, title: str = ''):
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(self.shap_values[idx], max_display=12, show=False)
        plt.title(f'SHAP Waterfall — {title or f"Amostra {idx}"}')
        plt.tight_layout()
        plt.show()

    def plot_dependence(self, feature: str, interaction: str = None):
        plt.figure(figsize=(10, 5))
        shap.dependence_plot(
            feature, self.shap_values.values, self.X_explained,
            interaction_index=interaction, show=False, alpha=0.5)
        plt.tight_layout()
        plt.show()

    def global_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            'feature':   self.X_explained.columns,
            'mean_shap': np.abs(self.shap_values.values).mean(axis=0),
        }).sort_values('mean_shap', ascending=False)
