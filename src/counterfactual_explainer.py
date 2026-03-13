"""
counterfactual_explainer.py
───────────────────────────
Módulo de Counterfactual Explanations do XAI Framework.
Responde: "O que precisaria mudar para obter uma decisão diferente?"

Autor: Gabriel Alessi Naumann
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PALETTE = ['#60a5fa', '#f87171', '#34d399']


class CounterfactualExplainer:
    """
    Módulo de Counterfactual Explanations.
    Busca a perturbação mínima para mudar a decisão do modelo,
    respeitando features imutáveis (ex: idade, gênero).
    """

    def __init__(self, model, X_train: pd.DataFrame,
                 feature_names: list,
                 feature_ranges: dict = None,
                 immutable_features: list = None):
        self.model              = model
        self.X_train            = X_train
        self.feature_names      = feature_names
        self.immutable_features = immutable_features or []
        self.feature_ranges     = feature_ranges or {
            f: (X_train[f].min(), X_train[f].max()) for f in feature_names
        }

    def find_counterfactual(self, instance: pd.Series,
                             target_class: int = 0,
                             max_iter: int = 1000,
                             step_size: float = 0.05,
                             threshold: float = 0.5) -> dict:
        cf = instance.copy()
        original_prob = self.model.predict_proba(cf.values.reshape(1, -1))[0, 1]
        original_pred = int(original_prob >= threshold)

        if original_pred == target_class:
            return {'status': 'already_target', 'instance': instance,
                    'counterfactual': cf, 'changes': {}, 'iterations': 0}

        changes = {}
        for iteration in range(max_iter):
            current_prob = self.model.predict_proba(cf.values.reshape(1, -1))[0, 1]
            if int(current_prob >= threshold) == target_class:
                return {'status': 'found', 'instance': instance,
                        'counterfactual': cf, 'changes': changes,
                        'original_prob': original_prob,
                        'final_prob': current_prob, 'iterations': iteration}

            mutable = [f for f in self.feature_names if f not in self.immutable_features]
            best_feature, best_val, best_delta = None, None, 0

            for feat in mutable:
                fmin, fmax = self.feature_ranges[feat]
                delta = (fmax - fmin) * step_size
                for direction in [1, -1]:
                    cf_test = cf.copy()
                    nv = np.clip(cf_test[feat] + direction * delta, fmin, fmax)
                    cf_test[feat] = nv
                    np_ = self.model.predict_proba(cf_test.values.reshape(1, -1))[0, 1]
                    change = abs(np_ - current_prob)
                    if ((target_class == 0 and np_ < current_prob) or
                            (target_class == 1 and np_ > current_prob)):
                        if change > best_delta:
                            best_delta = change
                            best_feature = (feat, nv)

            if best_feature:
                feat_name, new_val = best_feature
                old_val = cf[feat_name]
                cf[feat_name] = new_val
                changes[feat_name] = {
                    'from': round(float(old_val), 4),
                    'to':   round(float(new_val), 4),
                    'delta': round(float(new_val - old_val), 4)
                }

        return {'status': 'not_found', 'instance': instance,
                'counterfactual': cf, 'changes': changes, 'iterations': max_iter}

    def generate_report(self, result: dict) -> str:
        if result['status'] != 'found':
            return 'Não foi possível gerar uma explicação counterfactual.'

        changes = result['changes']
        orig_p  = result.get('original_prob', 0)
        final_p = result.get('final_prob', 0)

        lines = ['=' * 60, 'RELATÓRIO DE DECISÃO DE CRÉDITO', '=' * 60,
                 f'Probabilidade de inadimplência: {orig_p*100:.1f}%',
                 f'Decisão: {"❌ NEGADO" if orig_p >= 0.5 else "✅ APROVADO"}', '',
                 'Mudanças necessárias para aprovação:', '']
        for feat, vals in changes.items():
            direction = 'Reduzir' if vals['delta'] < 0 else 'Aumentar'
            lines.append(f'  • {direction} "{feat}": '
                         f'{vals["from"]:.3f} → {vals["to"]:.3f} (Δ {vals["delta"]:+.3f})')
        lines += ['', f'Com estas mudanças, prob. cairia para {final_p*100:.1f}%.',
                  '=' * 60]
        return '\n'.join(lines)
