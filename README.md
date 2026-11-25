# mlops-Deeplearning-project-2026
# DeepFake Shield AI

Plateforme MLOps de bout en bout pour détecter automatiquement les images de visages deepfake.

## Équipe

| Membre | Rôle |
|---|---|
| **Hadil Mhadhbi** | Data & ML Lead : données, pipeline DVC, modèles deep learning, MLflow |
| **Siwar Gammoudi** | MLOps & Monitoring Lead : FastAPI, Docker, CI/CD, Prefect, Evidently |

**Encadrant :** M. Haythem Ghazouani

## Objectif

Les visages générés par IA sont devenus impossibles à distinguer à l'œil nu et servent à la fraude à l'identité, au contournement du KYC et à la désinformation.
DeepFake Shield AI classe chaque image comme **réelle** ou **fake** pour bloquer ou signaler les images suspectes, avec un objectif de **≥ 90 % de deepfakes détectés** et **< 5 % de faux positifs**.
Le modèle est versionné, servi par une API, surveillé en production et réentraîné automatiquement en cas de dérive.

## Dataset

- **140k Real and Fake Faces** : https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

Le cadrage complet se trouve dans [SYNOPSIS.md](SYNOPSIS.md).

## Stack MLOps

- **DVC** : versionnage des données et pipeline
- **MLflow** : suivi des expériences et Model Registry
- **FastAPI** : API d'inférence
- **Docker** : conteneurisation
- **GitHub Actions** : intégration continue
- **CML** : rapports de modèle dans les Pull Requests
- **Prefect 3.x** : orchestration et planification
- **Evidently AI** : détection de la dérive des données

## Structure prévue du dépôt

```text
.
├── .github/
│   └── workflows/        # Pipelines CI/CD (GitHub Actions + CML)
├── data/                 # Données versionnées avec DVC
├── models/               # Modèles entraînés et exportés (ONNX)
├── pipelines/            # Flows Prefect
├── src/                  # Code source du package
├── tests/                # Tests Pytest
├── dvc.yaml              # Pipeline DVC
├── Dockerfile            # Image Docker de l'API
├── docker-compose.yml    # Orchestration des services
└── pyproject.toml        # Dépendances et configuration (Poetry)
```

## Avancement

- [x] **Jalon 1** : synopsis ✅
- [ ] **Jalon 2** : DVC + MLflow + premiers tests
- [ ] **Jalon 3** : FastAPI + Docker + CI
- [ ] **Jalon 4** : Prefect + dérive + dashboard
- [ ] **Livrable final** : tag `v1.0-release`

---

*Projet de module MLOps 2026/2027*
