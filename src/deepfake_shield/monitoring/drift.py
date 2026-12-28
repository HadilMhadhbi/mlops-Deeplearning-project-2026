"""Calcul de la dérive entre les données de référence et un lot de production.

Pour chaque variable :

- variable numérique : test de Kolmogorov-Smirnov à deux échantillons ;
- variable catégorielle : test du Chi² d'indépendance sur les effectifs ;
- toutes : Population Stability Index (PSI), calculé explicitement :

      PSI = Σ (p_prod,i − p_ref,i) × ln(p_prod,i / p_ref,i)

  sur des intervalles définis par les quantiles de la référence (numérique)
  ou sur les modalités (catégorielle).

Une variable est **en dérive** si le test est significatif (p < alpha) et si
son PSI dépasse ``psi_drift`` : avec des milliers d'images, un test seul
détecterait des écarts minuscules sans importance. La dérive est
**critique** (réentraînement) si la part de variables en dérive atteint
``drift_share_threshold`` ou si le PSI d'une variable clé atteint ``psi_critical``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from deepfake_shield.features.image_features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

EPSILON = 1e-4
DEFAULT_KEY_FEATURES = ("nettete", "energie_hf", "niveau_compression")


@dataclass
class FeatureDrift:
    """Résultat de dérive pour une variable."""

    feature: str
    kind: str
    test: str
    statistic: float
    p_value: float
    psi: float
    drifted: bool
    critical: bool


@dataclass
class DriftReport:
    """Résultat de dérive pour un lot de production."""

    reference_size: int
    current_size: int
    features: list[FeatureDrift]
    drift_share: float
    n_drifted: int
    max_psi: float
    critical: bool
    reasons: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convertit le rapport en dictionnaire sérialisable en JSON."""
        return asdict(self)

    def feature(self, name: str) -> FeatureDrift:
        """Renvoie le résultat d'une variable."""
        return next(item for item in self.features if item.feature == name)


def _psi_from_proportions(reference: np.ndarray, current: np.ndarray) -> float:
    reference = np.clip(reference, EPSILON, None)
    current = np.clip(current, EPSILON, None)
    return float(np.sum((current - reference) * np.log(current / reference)))


def psi_numeric(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """PSI d'une variable numérique, sur les déciles (par défaut) de la référence.

    Args:
        reference: Valeurs de référence.
        current: Valeurs de production.
        bins: Nombre d'intervalles de même effectif dans la référence.

    Returns:
        Le PSI (0 = distributions identiques ; ≥ 0.2 = changement important).
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    # Intervalles ]e(i-1), e(i)] ; le maximum de la référence est une borne, pour que les
    # valeurs de production qui le dépassent forment leur propre intervalle (sinon une
    # variable constante en référence ne pourrait jamais dériver).
    edges = np.unique(np.append(quantiles, reference.max()))
    size = len(edges) + 1
    ref_counts = np.bincount(np.searchsorted(edges, reference, side="left"), minlength=size)
    cur_counts = np.bincount(np.searchsorted(edges, current, side="left"), minlength=size)
    return _psi_from_proportions(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum())


def psi_categorical(reference: Sequence[Any], current: Sequence[Any]) -> float:
    """PSI d'une variable catégorielle, sur l'union des modalités observées."""
    reference = pd.Series(reference).astype(str)
    current = pd.Series(current).astype(str)
    categories = sorted(set(reference) | set(current))
    ref = reference.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    cur = current.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    return _psi_from_proportions(ref, cur)


def ks_test(reference: Sequence[float], current: Sequence[float]) -> tuple[float, float]:
    """Test de Kolmogorov-Smirnov à deux échantillons. Renvoie (statistique, p-value)."""
    result = stats.ks_2samp(np.asarray(reference, float), np.asarray(current, float))
    return float(result.statistic), float(result.pvalue)


def chi2_test(reference: Sequence[Any], current: Sequence[Any]) -> tuple[float, float]:
    """Test du Chi² sur la table de contingence (référence / production × modalités)."""
    reference = pd.Series(reference).astype(str)
    current = pd.Series(current).astype(str)
    categories = sorted(set(reference) | set(current))
    if len(categories) < 2:
        return 0.0, 1.0
    table = np.array(
        [
            reference.value_counts().reindex(categories, fill_value=0).to_numpy(),
            current.value_counts().reindex(categories, fill_value=0).to_numpy(),
        ]
    )
    statistic, p_value, _, _ = stats.chi2_contingency(table)
    return float(statistic), float(p_value)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    alpha: float = 0.05,
    psi_drift: float = 0.1,
    psi_critical: float = 0.2,
    drift_share_threshold: float = 0.3,
    key_features: Sequence[str] = DEFAULT_KEY_FEATURES,
) -> DriftReport:
    """Compare un lot de production à la référence, variable par variable.

    Args:
        reference: Variables des images de référence (entraînement).
        current: Variables du lot de production.
        numeric_features: Variables testées avec KS.
        categorical_features: Variables testées avec le Chi².
        alpha: Seuil de significativité des tests.
        psi_drift: PSI minimal pour qu'un écart significatif compte comme dérive.
        psi_critical: PSI à partir duquel une variable clé déclenche l'alerte.
        drift_share_threshold: Part de variables en dérive qui déclenche l'alerte.
        key_features: Variables dont le PSI peut, à lui seul, déclencher l'alerte.

    Returns:
        Le rapport de dérive.

    Raises:
        ValueError: Si un des deux jeux est vide.
    """
    if reference.empty or current.empty:
        raise ValueError("Les données de référence et de production ne doivent pas être vides.")

    results = []
    for name in [*numeric_features, *categorical_features]:
        numeric = name in numeric_features
        if numeric:
            statistic, p_value = ks_test(reference[name], current[name])
            psi = psi_numeric(reference[name], current[name])
        else:
            statistic, p_value = chi2_test(reference[name], current[name])
            psi = psi_categorical(reference[name], current[name])
        drifted = p_value < alpha and psi >= psi_drift
        results.append(
            FeatureDrift(
                feature=name,
                kind="numérique" if numeric else "catégorielle",
                test="Kolmogorov-Smirnov" if numeric else "Chi²",
                statistic=statistic,
                p_value=p_value,
                psi=psi,
                drifted=drifted,
                critical=drifted and psi >= psi_critical and name in key_features,
            )
        )

    n_drifted = sum(result.drifted for result in results)
    drift_share = n_drifted / len(results)
    reasons = []
    if drift_share >= drift_share_threshold:
        reasons.append(
            f"{drift_share:.0%} des variables en dérive (seuil {drift_share_threshold:.0%})"
        )
    for result in results:
        if result.critical:
            reasons.append(f"PSI de « {result.feature} » = {result.psi:.2f} (seuil {psi_critical})")
    return DriftReport(
        reference_size=len(reference),
        current_size=len(current),
        features=results,
        drift_share=drift_share,
        n_drifted=n_drifted,
        max_psi=max(result.psi for result in results),
        critical=bool(reasons),
        reasons=reasons,
        thresholds={
            "alpha": alpha,
            "psi_drift": psi_drift,
            "psi_critical": psi_critical,
            "drift_share": drift_share_threshold,
        },
    )
