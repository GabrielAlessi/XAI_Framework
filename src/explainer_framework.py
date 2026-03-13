"""
explainer_framework.py
──────────────────────
Classe unificada do XAI Framework.
Orquestra SHAP, LIME, Permutation Importance e Counterfactuals
em uma interface única e reutilizável.

Uso:
    xai = ExplainerFramework(model, X_train, X_test, y_test, feature_names)
    xai.fit_all()
    xai.explain_instance(idx=42)
    xai.global_summary()

Autor: Gabriel Alessi Naumann
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from datetime import datetime

from shap_explainer          import SHAPExplainer
from lime_explainer          import LIMEExplainer
from permutation_explainer   import PermutationImportanceExplainer
from counterfactual_explainer import CounterfactualExplainer


class ExplainerFramework:
    """
    Framework unificado de Explainable AI.

    Parâmetros
    ----------
    model               : modelo treinado (sklearn/xgboost compatível)
    X_train             : dados de treino (pd.DataFrame)
    X_test              : dados de teste (pd.DataFrame)
    y_test              : labels de teste
    feature_names       : lista com nomes das features
    model_type          : 'tree' para TreeExplainer, 'kernel' para KernelExplainer
    immutable_features  : features que não podem ser alteradas no counterfactual
    """

    def __init__(self, model, X_train, X_test, y_test,
                 feature_names: list,
                 model_type: str = 'tree',
                 immutable_features: list = None):
        self.model         = model
        self.X_train       = X_train
        self.X_test        = X_test
        self.y_test        = y_test
        self.feature_names = feature_names
        self.model_type    = model_type
        self.immutable     = immutable_features or []

        self.shap_explainer = None
        self.lime_explainer = None
        self.perm_explainer = None
        self.cf_explainer   = None
        self._fitted = {'shap': False, 'lime': False, 'perm': False, 'cf': False}

    def fit_all(self):
        print('🔧 Inicializando ExplainerFramework...')
        self._fit_shap()
        self._fit_lime()
        self._fit_perm()
        self._fit_cf()
        print('\n✅ Framework pronto! Todos os módulos inicializados.')
        return self

    def _fit_shap(self):
        print('  ⏳ SHAP...')
        self.shap_explainer = SHAPExplainer(self.model, self.X_train, self.model_type)
        self.shap_explainer.compute(self.X_test)
        self._fitted['shap'] = True
        print('  ✅ SHAP pronto')

    def _fit_lime(self):
        print('  ⏳ LIME...')
        self.lime_explainer = LIMEExplainer(self.model, self.X_train, self.feature_names)
        self._fitted['lime'] = True
        print('  ✅ LIME pronto')

    def _fit_perm(self):
        print('  ⏳ Permutation Importance...')
        self.perm_explainer = PermutationImportanceExplainer(
            self.model, self.X_test, self.y_test, n_repeats=10)
        self.perm_explainer.compute()
        self._fitted['perm'] = True
        print('  ✅ Permutation Importance pronto')

    def _fit_cf(self):
        print('  ⏳ Counterfactuals...')
        self.cf_explainer = CounterfactualExplainer(
            self.model, self.X_train, self.feature_names,
            immutable_features=self.immutable)
        self._fitted['cf'] = True
        print('  ✅ Counterfactuals pronto')

    def explain_instance(self, idx: int):
        instance = self.X_test.iloc[idx]
        prob     = self.model.predict_proba(instance.values.reshape(1, -1))[0, 1]
        pred     = int(prob >= 0.5)
        real     = int(self.y_test.iloc[idx])

        print(f'\n{"="*55}')
        print(f'EXPLICAÇÃO — Instância #{idx}')
        print(f'{"="*55}')
        print(f'Prob. inadimplência: {prob:.4f}')
        print(f'Predição: {"Inadimplente" if pred==1 else "Adimplente"} | '
              f'Real: {"Inadimplente" if real==1 else "Adimplente"}\n')

        if self._fitted['shap']:
            self.shap_explainer.plot_waterfall(idx, f'Instância #{idx}')
        if self._fitted['lime']:
            self.lime_explainer.plot_explanation(instance.values, title=f'Instância #{idx}')
        if self._fitted['cf'] and pred == 1:
            result = self.cf_explainer.find_counterfactual(instance, target_class=0)
            self.cf_explainer.generate_report(result)

    def global_summary(self):
        if self._fitted['shap']:
            self.shap_explainer.plot_summary(plot_type='bar')
        if self._fitted['perm']:
            self.perm_explainer.plot()

    def compare_importance_methods(self):
        from scipy.stats import spearmanr
        shap_imp = self.shap_explainer.global_importance().set_index('feature')['mean_shap']
        perm_imp = self.perm_explainer.importance_df().set_index('feature')['mean_drop']
        shap_norm = shap_imp / shap_imp.sum()
        perm_norm = perm_imp.clip(lower=0) / perm_imp.clip(lower=0).sum()
        df_comp = pd.concat([shap_norm.rename('SHAP'), perm_norm.rename('Permutation')],
                             axis=1).fillna(0).sort_values('SHAP', ascending=False)
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(df_comp))
        ax.bar(x - 0.2, df_comp['SHAP'],        0.35, label='SHAP',        alpha=0.85)
        ax.bar(x + 0.2, df_comp['Permutation'], 0.35, label='Permutation', alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(df_comp.index, rotation=30, ha='right', fontsize=9)
        ax.set_title('SHAP vs Permutation Importance')
        ax.legend()
        plt.tight_layout()
        plt.show()
        corr, p = spearmanr(df_comp['SHAP'].rank(), df_comp['Permutation'].rank())
        print(f'Correlação de Spearman: ρ = {corr:.4f} (p={p:.4f})')
