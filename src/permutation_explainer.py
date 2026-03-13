"""
permutation_explainer.py
────────────────────────
Módulo de Permutation Importance do XAI Framework.
Mede o impacto na performance ao embaralhar cada feature individualmente.

Autor: Gabriel Alessi Naumann
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

SEED = 42
PALETTE = ['#60a5fa', '#818cf8', '#a78bfa', '#34d399', '#fbbf24', '#f87171']


class PermutationImportanceExplainer:
    """
    Módulo de Permutation Importance.
    Funciona com qualquer modelo e qualquer métrica sklearn.
    """

    def __init__(self, model, X_val: pd.DataFrame, y_val,
                 n_repeats: int = 20, metric: str = 'roc_auc'):
        self.model     = model
        self.X_val     = X_val
        self.y_val     = y_val
        self.n_repeats = n_repeats
        self.metric    = metric
        self.result    = None

    def compute(self):
        self.result = permutation_importance(
            self.model, self.X_val, self.y_val,
            n_repeats    = self.n_repeats,
            random_state = SEED,
            scoring      = self.metric,
            n_jobs       = -1,
        )
        return self

    def importance_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            'feature':   self.X_val.columns,
            'mean_drop': self.result.importances_mean,
            'std_drop':  self.result.importances_std,
        }).sort_values('mean_drop', ascending=False)

    def plot(self, top_n: int = 15):
        df = self.importance_df().head(top_n)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        colors = [PALETTE[5] if v > 0 else PALETTE[3] for v in df['mean_drop']]
        axes[0].barh(df['feature'][::-1], df['mean_drop'][::-1],
                     xerr=df['std_drop'][::-1], color=colors[::-1], alpha=0.85,
                     error_kw={'ecolor': 'gray', 'alpha': 0.5})
        axes[0].axvline(0, color='gray', linewidth=0.8)
        axes[0].set_title(f'Queda média no {self.metric}')
        axes[0].set_xlabel(f'Δ {self.metric}')

        importances = self.result.importances[
            np.argsort(self.result.importances_mean)[::-1][:top_n]]
        bp = axes[1].boxplot(importances.T[:, ::-1], vert=False, patch_artist=True,
                             medianprops=dict(color='white', linewidth=2))
        for patch, color in zip(bp['boxes'], PALETTE * 10):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[1].set_yticklabels(df['feature'][::-1], fontsize=9)
        axes[1].axvline(0, color='gray', linewidth=0.8)
        axes[1].set_title('Distribuição das importâncias')

        plt.tight_layout()
        plt.show()
