# FICHE DE CADRAGE : SYNOPSIS DU PROJET MLOPS (SESSION 2026–2027)

> Fiche de cadrage du **Jalon 1 (Semaine 2)**, soumise pour validation à M. Haythem Ghazouani — Module MLOps & Industrialisation de l'IA.

---

## 1. Informations Générales & Équipe

* **Titre du Projet :** DeepFake Shield AI — Plateforme MLOps de détection des images de visages deepfake
* **Taille du groupe :** 2 étudiants (binôme) — Groupe [NUMERO_GROUPE]
* **Membres de l'équipe :**
  1. **Étudiante 1 (Lead Data, DVC & Modeling/MLflow) :** Mhadhbi Hadil — Email : `[EMAIL_HADIL]`
     Collecte du dataset, EDA, extraction des features, pipeline DVC et remote, modèles deep learning, MLflow Tracking & Model Registry.
  2. **Étudiante 2 (Lead Serving, CI/CD & Observabilité) :** Gammoudi Siwar — Email : `[EMAIL_SIWAR]`
     API FastAPI, Docker, GitHub Actions + CML, orchestration Prefect, déploiement Blue/Green, détection de dérive et export Prometheus.
* **Encadrant :** M. Haythem Ghazouani
* **Lien vers le Dépôt GitHub :** https://github.com/HadilMhadhbi/mlops-Deeplearning-project-2026

---

## 2. Problématique Métier & Cas d'Usage

* **Contexte Business :** Sécurité numérique et vérification d'identité (banques en ligne, plateformes KYC, réseaux sociaux). Les visages générés par IA servent à la fraude à l'identité, au contournement du KYC, à la désinformation et à l'usurpation de profils. L'œil humain ne distingue plus un vrai visage d'un visage généré.
* **Décision assistée ou automatisée :** Chaque image soumise reçoit une probabilité d'être fausse. Au-dessus du seuil, elle est **automatiquement bloquée ou signalée** pour revue humaine avant sa publication ou la validation du dossier.
* **Objectif métier quantifié (KPI) :** Détecter **au moins 90 % des images fausses** avec **moins de 5 % de faux positifs**.

---

## 3. Formulation Machine Learning & Choix du Dataset

* **Type de problème ML :** Classification binaire
* **Variable Cible (`Target`) :** `label` — `0` = image réelle, `1` = image fake
* **Source du Dataset :**
  * Principal : *140k Real and Fake Faces* — https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
    (70 000 vraies FFHQ + 70 000 fausses StyleGAN, 256×256, déjà séparées en train/valid/test).
    Licence : Kaggle indique « Other (specified in description) ». Les vraies images proviennent de FFHQ (NVIDIA), publié sous **CC BY-NC-SA 4.0** ; les fausses sont générées par StyleGAN. Usage **académique non commercial** uniquement.
  * Production simulée (dérive) : *Deepfake and Real Images* — https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images
    Licence : « Unknown » sur Kaggle, mais les images proviennent du dataset **OpenForensics** (Le et al., ICCV 2021, https://doi.org/10.5281/zenodo.5528418), publié sous **CC BY 4.0** (citation des auteurs obligatoire).
* **Volume et dimensions :** sous-ensemble équilibré de **10 000 à 20 000 images** redimensionnées en 128×128 (**< 100 Mo**, versionné avec DVC).
  Le pipeline produit une table de **10 000 à 20 000 lignes** (une par image) et **13 colonnes** : 12 variables + la cible.
* **Variables prédictives clés :**
  * *Variables numériques (8) :* luminosité, contraste, netteté (variance du Laplacien), saturation, entropie, énergie haute fréquence (FFT), largeur, taille du fichier.
  * *Variables catégorielles (4) :* format, niveau de compression, résolution, source.
  * Le modèle CNN reçoit les pixels ; ces variables servent à la **validation des données** et aux **tests de dérive** (KS, χ², PSI).
  * ⚠️ La variable `source` sert **uniquement au suivi de la dérive** : elle n'entre jamais dans le modèle car elle révèle le label.
* **Modèles comparés dans MLflow :** CNN de base, MobileNetV2 et EfficientNet-B0 (transfer learning), export du champion en ONNX.
* **Métriques ML cibles :** F1-Score ≥ 0.90, ROC-AUC ≥ 0.95, latence d'inférence < 200 ms par image.

---

## 4. Architecture MLOps Prévisionnelle

| Composant MLOps | Outil & Configuration retenue |
|---|---|
| **Versioning Données** | DVC avec remote storage local (`dvc.yaml` : `prepare → features → train → evaluate`) |
| **Tracking & Registry** | MLflow Tracking Server local (`http://127.0.0.1:5000`) & Model Registry (promotion du champion en *Production*) |
| **Microservice Inférence** | API REST FastAPI (`POST /predict`, `POST /predict/batch`, `GET /health`) avec Swagger automatique |
| **Validation des données** | Schémas Pydantic stricts (format, taille et dimensions de l'image) |
| **Packaging & Isolation** | Image Docker multi-stage `python:3.11-slim`, utilisateur non-root & `docker-compose.yml` |
| **Intégration Continue (CI)** | GitHub Actions : Linting (`flake8`, `black`) + Pytest (couverture > 75 %) |
| **Rapports CML** | Publication automatique des courbes (ROC, matrice de confusion) et métriques en commentaire de PR |
| **Orchestration** | Prefect 3.x (tâches `@task` avec retries, flow `@flow` d'entraînement, `prefect.yaml`, Work Pool, CRON) |
| **Déploiement Continu** | Stratégie Zero-Downtime **Blue/Green** (deux conteneurs API derrière un reverse proxy Nginx) |
| **Surveillance de Dérive** | Tests Kolmogorov-Smirnov (numérique), χ² (catégoriel) et calcul formel du PSI, rapport HTML interactif |
| **Export Métriques** | Format OpenMetrics Prometheus (`/metrics` : latence, nombre de prédictions, score de dérive) |
| **Boucle de Rétroaction** | Déclenchement automatique du réentraînement si `drift_share >= 0.30` |

**Bonus prévu :** interface de démo **Gradio** connectée à l'API.

---

## 5. Scénario de Dérive de Données (Data Drift) Simulé

* **Quelles variables vont dériver en production ?** La **netteté**, l'**énergie haute fréquence** et le **niveau de compression**. La production contient des deepfakes issus d'autres techniques de génération (dataset *Deepfake and Real Images*), plus compressés et plus flous que la référence (FFHQ + StyleGAN).
* **Méthode d'injection de la dérive :** Module `DriftSimulator` qui construit des lots de production en mélangeant une part croissante d'images du second dataset, et applique une compression JPEG plus forte et un flou gaussien.
* **Seuil d'alerte :** PSI ≥ 0.20 sur une variable clé **ou** proportion de variables en dérive (`drift_share`) ≥ 30 %.
* **Comportement autonome du système :** Exposition du score de dérive sur `/metrics` (alerte Prometheus), appel automatique du flow Prefect de réentraînement, évaluation du nouveau modèle et mise à jour du MLflow Model Registry s'il est meilleur.

---

## 6. Planning Prévisionnel & Validation Enseignant

* [ ] **Jalon 1 (S2) :** Dépôt initialisé, Synopsis rédigé, Dataset importé sous DVC
* [ ] **Jalon 2 (S4) :** Pipeline DVC + MLflow fonctionnels, 1ers tests Pytest
* [ ] **Jalon 3 (S5) :** API FastAPI opérationnelle, Dockerfile validé, Workflow CI actif
* [ ] **Jalon 4 (S6) :** Flow Prefect orchestré, Détection de drift & Prometheus
* [ ] **Jalon Final (S8) :** Tag `v1.0-release`, Rapport PDF et Soutenance

> **Avis de l'Enseignant :** `[  ] VALIDÉ  /  [  ] À REVOIR`
> **Commentaires :**
