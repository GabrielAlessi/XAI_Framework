"""
lime_explainer.py
─────────────────
Módulo LIME do XAI Framework.
Cria um modelo linear local para aproximar qualquer modelo caixa-preta.

Autor: Gabriel Alessi Naumann
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lime
import lime.lime_tabular

SEED = 42
PALETTE = ['#60a5fa', '#f87171']


class LIMEExplainer:
    """
    Módulo de explicabilidade via LIME.
    Cria um modelo linear local para aproximar qualquer modelo caixa-preta.
    """

    def __init__(self, model, X_train: pd.DataFrame,
                 feature_names: list, class_names: list = None):
        self.model         = model
        self.feature_names = feature_names
        self.class_names   = class_names or ['Adimplente', 'Inadimplente']
        self.explainer     = lime.lime_tabular.LimeTabularExplainer(
            training_data         = X_train.values,
            feature_names         = feature_names,
            class_names           = self.class_names,
            mode                  = 'classification',
            discretize_continuous = True,
            random_state          = SEED,
        )

    def explain_instance(self, instance: np.ndarray,
                         num_features: int = 10,
                         num_samples: int = 5000):
        return self.explainer.explain_instance(
            data_row   = instance,
            predict_fn = self.model.predict_proba,
            num_features = num_features,
            num_samples  = num_samples,
        )

    def plot_explanation(self, instance: np.ndarray,
                         title: str = '', num_features: int = 10):
        exp = self.explain_instance(instance, num_features)
        feats   = exp.as_list()
        names   = [f[0] for f in feats]
        weights = [f[1] for f in feats]
        colors  = [PALETTE[1] if w > 0 else PALETTE[0] for w in weights]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(weights)), weights[::-1], color=colors[::-1], alpha=0.85)
        ax.set_yticks(range(len(weights)))
        ax.set_yticklabels(names[::-1], fontsize=9)
        ax.axvline(0, color='gray', linewidth=0.8)
        ax.set_xlabel('Peso LIME')
        ax.set_title(f'LIME Explanation — {title}')
        prob = self.model.predict_proba(instance.reshape(1, -1))[0, 1]
        ax.text(0.02, 0.98, f'Prob.: {prob:.3f}', transform=ax.transAxes,
                va='top', bbox=dict(boxstyle='round', alpha=0.3))
        plt.tight_layout()
        plt.show()
        return exp
