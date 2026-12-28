---
title: "DeepFake Shield AI — Plateforme MLOps de détection des images de visages deepfake"
subtitle: "Rapport de projet — Module MLOps & Industrialisation de l'IA 2026/2027"
author: "Hadil Mhadhbi & Siwar Gammoudi — Encadrant : M. Haythem Ghazouani"
---

# 1. Problématique métier

Les visages générés par IA (GAN, modèles de diffusion, échanges de visages) servent à la fraude à l'identité, au contournement des procédures KYC, à la désinformation et à l'usurpation de profils. L'œil humain ne les distingue plus des vrais visages.

DeepFake Shield AI attribue à chaque image soumise une probabilité d'être un deepfake. Au-dessus du seuil de décision (0,5), l'image est **bloquée ou signalée** avant sa publication ou la validation d'un dossier.

| Objectif | Cible |
|---|---|
| Deepfakes détectés (rappel de la classe fake) | ≥ 90 % |
| Faux positifs (vraies images signalées) | < 5 % |
| F1-score / ROC-AUC sur le jeu de test | ≥ 0,90 / ≥ 0,95 |
| Latence d'inférence | < 200 ms par image |

**Données.** Le modèle est entraîné sur *140k Real and Fake Faces* (70 000 visages réels FFHQ, CC BY-NC-SA 4.0, et 70 000 visages StyleGAN). La production est simulée par *Deepfake and Real Images*, issu d'OpenForensics (Le et al., ICCV 2021, CC BY 4.0) : d'autres techniques de manipulation, des images plus compressées. Nous en tirons un sous-ensemble équilibré de 10 000 images 128×128 (7 000 / 1 500 / 1 500 pour l'entraînement, la validation et le test) et un lot de 2 000 images de production.

Pour chaque image, le pipeline calcule 12 variables : 8 numériques (luminosité, contraste, netteté par variance du Laplacien, saturation, entropie, énergie haute fréquence par FFT, largeur, taille du fichier) et 4 catégorielles (format, niveau de compression estimé à partir des tables de quantification JPEG, résolution, source). Le CNN lit les pixels ; ces variables servent à valider les données et à mesurer la dérive. La variable `source` révèle le label : elle n'est jamais donnée au modèle.

# 2. Architecture

| Pilier | Mise en œuvre |
|---|---|
| Qualité du code | Package `src/deepfake_shield` (données, features, modèles, monitoring, API), typage, docstrings, `flake8`, `black` |
| Données | DVC : pipeline `prepare → features`, `prepare → train → evaluate` ; paramètres dans `params.yaml` ; stockage distant local |
| Expérimentation | MLflow Tracking (un run par modèle) et Model Registry (alias `candidate` puis `production`) ; export ONNX |
| Service | FastAPI + Pydantic ; inférence ONNX Runtime sans PyTorch ; image Docker multi-stage `python:3.11-slim`, utilisateur non-root |
| CI/CD | GitHub Actions : lint, Pytest (couverture ≥ 75 %), build et test de l'image Docker, rapport CML sur les Pull Requests |
| Orchestration et déploiement | Prefect 3 (flows, tâches avec retries, Work Pool, CRON) ; Blue/Green derrière Nginx |
| Monitoring | KS, χ² et PSI ; rapport HTML ; métriques Prometheus et règles d'alerte ; réentraînement automatique |

**Reproductibilité.** `git clone`, `dvc pull` puis `pytest` reconstituent le projet. Le tirage des images est fixé par une graine, et `dvc repro` ne relance que les étapes dont le code, les données ou les paramètres ont changé.

**Choix notables.**

- *Prétraitement unique.* L'API et l'entraînement utilisent le même prétraitement ; un test vérifie qu'ils produisent des tableaux identiques au bit près.
- *Image Docker légère.* L'API ne charge que le modèle ONNX : ni PyTorch ni MLflow dans l'image.
- *Promotion contrôlée.* L'entraînement enregistre le champion avec l'alias `candidate`. L'évaluation ne le passe en `production` que si tous les objectifs sont atteints sur le jeu de test.

# 3. Résultats comparatifs (MLflow)

<!-- RESULTATS_MODELES -->
*À compléter avec `reports/train_metrics.json` et `reports/metrics.json`.*
<!-- /RESULTATS_MODELES -->

# 4. Orchestration Prefect

Deux flows sont déclarés dans `prefect.yaml` sur le Work Pool `deepfake-pool` (type *process*) :

| Déploiement | Enchaînement | Déclenchement |
|---|---|---|
| `surveillance-quotidienne` | `measure_drift` (simulation d'un lot, KS/χ²/PSI, rapports) → `log_to_mlflow` → sous-flow de réentraînement si la dérive est critique | CRON `0 6 * * *` |
| `reentrainement-manuel` | `run_command("dvc exp run -S prepare.drift_train_per_class=500")` → `run_command("dvc push")` → `read_evaluation` | À la demande ou appelé par la surveillance |

Les tâches qui lancent DVC sont réessayées deux fois (30 s d'intervalle) ; le calcul de dérive une fois. Le réentraînement ajoute 500 images de production par classe à l'entraînement, ce qui permet au modèle de s'adapter aux nouveaux deepfakes. L'étape `evaluate` décide ensuite de la promotion dans le Model Registry.

# 5. Intégration et déploiement continus

**Tests.** <!-- TESTS -->La suite Pytest couvre chaque brique : inventaire des datasets (dossier et zip), échantillonnage équilibré et reproductible, estimation de la qualité JPEG, variables d'image, mini-entraînement de bout en bout avec MLflow et Model Registry, équivalence PyTorch/ONNX, API (validation, mode dégradé, métriques), calcul de dérive, flows Prefect sur un serveur temporaire, déploiement Blue/Green et démo Gradio.<!-- /TESTS -->

**Workflow GitHub Actions.** Trois jobs : *lint + tests* (`flake8`, `black --check`, Pytest avec `--cov-fail-under=75`), *docker* (build puis démarrage de l'image et appel de `/health`), et *rapport CML* sur les Pull Requests. Ce dernier publie en commentaire la comparaison des modèles, les métriques de test face aux objectifs, la matrice de confusion et la courbe ROC.

**Déploiement Blue/Green.** Deux conteneurs d'API (`api-blue`, `api-green`) tournent derrière Nginx. `deploy/blue_green.py deploy` copie le nouveau champion vers la couleur inactive, la redémarre, attend que `/health` confirme le modèle chargé, puis recharge Nginx sans coupure. Si le contrôle échoue, le trafic reste sur l'ancienne version ; `rollback` y revient instantanément.

# 6. Analyse de la dérive

**Méthode.** Pour chaque variable, nous comparons la référence (les 7 000 images d'entraînement) à un lot de production de 1 000 images :

- variables numériques : test de Kolmogorov-Smirnov à deux échantillons ;
- variables catégorielles : test du χ² sur la table de contingence ;
- toutes : PSI = Σ (p_prod − p_ref) × ln(p_prod / p_ref), sur les déciles de la référence (numériques) ou sur les modalités (catégorielles).

Avec des milliers d'images, un test seul déclare significatifs des écarts minimes. Une variable n'est donc **en dérive** que si p < 0,05 **et** PSI ≥ 0,1. L'alerte est **critique** si le PSI d'une variable clé (netteté, énergie haute fréquence, niveau de compression) atteint 0,20, ou si au moins 30 % des variables dérivent.

**Résultats.** Le simulateur fait varier la part d'images de production dans le lot :

| Part de production | Variables en dérive | Alerte critique | PSI les plus élevés |
|---|---|---|---|
| 0 % | 0 / 12 | Non | tous < 0,02 |
| 25 % | 3 / 12 | Oui | niveau de compression 2,03 ; taille du fichier 0,34 |
| 50 % | 5 / 12 (42 %) | Oui | niveau de compression 4,60 ; taille du fichier 1,09 ; netteté 0,19 |
| 100 % | 9 / 12 (75 %) | Oui | niveau de compression 18,4 ; taille du fichier 7,6 ; netteté 0,60 |

**Lecture.**

- *Pas de fausse alerte.* Un lot tiré de la même distribution que l'entraînement ne fait dériver aucune variable.
- *Signal principal.* Le niveau de compression est le premier signal : les images d'entraînement sont des JPEG de qualité 95 environ, celles de production de qualité 75. Avec la taille des fichiers, c'est la signature d'une chaîne d'acquisition différente.
- *Netteté.* Elle dérive plus progressivement (PSI 0,19 à 50 %, 0,60 à 100 %) : les images de production sont plus floues, ce qui affaiblit les artefacts haute fréquence dont dépend le détecteur.
- *Variable `source`.* Elle dérive mécaniquement dès que des images de production arrivent. Elle sert au suivi, jamais au modèle.

**Boucle de rétroaction.** Chaque analyse écrit `reports/drift/latest.json`. L'API l'expose sur `/metrics` (`deepfake_drift_share`, `deepfake_drift_critical`, `deepfake_feature_psi{feature=…}`), et Prometheus lève l'alerte `DeriveDonneesCritique`. En parallèle, le flow Prefect appelle le réentraînement, dont le résultat est promu dans le Model Registry puis déployé en Blue/Green.

# 7. Limites et perspectives

- **Calcul.** L'entraînement sur CPU limite le projet à 10 000 images 128×128 et 3 époques ; un GPU permettrait des images 256×256 et des époques plus nombreuses.
- **Généralisation.** Un détecteur entraîné sur StyleGAN généralise mal aux autres techniques de génération. C'est précisément ce que la surveillance de dérive détecte et ce que le réentraînement corrige.
- **Seuil de décision.** Il reste à 0,5. Il pourrait être calibré sur la validation pour respecter la contrainte métier de moins de 5 % de faux positifs.
- **Labels en production.** Le scénario suppose de disposer de labels pour les images de production réintégrées à l'entraînement ; en pratique, ils viendraient de la revue humaine des images signalées.

# Références

- xhlulu, *140k Real and Fake Faces*, Kaggle (FFHQ, NVIDIA, CC BY-NC-SA 4.0 ; visages StyleGAN).
- Le, T.-N., Nguyen, H. H., Yamagishi, J., & Echizen, I. (2021). *OpenForensics: Multi-Face Forgery Detection And Segmentation In-The-Wild Dataset* [V.1.0.0]. Zenodo. https://doi.org/10.5281/zenodo.5528418
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
