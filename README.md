# MediStack AI Lab

Interactive Machine Learning laboratory for medical classification, developed as a fourth-year FinTech engineering project at ESPRIT.

## Research and methodology

Inspired by [A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets](https://doi.org/10.1007/s12553-024-00835-w) (2024).

- Three datasets: Pima Diabetes, Early Stage Diabetes and Chronic Kidney Disease.
- 15 model configurations, 225 outer-fold evaluations and six performance metrics.
- Nested cross-validation, preprocessing comparison, adaptive stacking and decision threshold optimization.

## Selected results

On Pima Diabetes, threshold optimization increased mean F1 from 64.10% to 70.25% and recall from 62.36% to 84.33%. These improvements did not generalize to every dataset. The project is educational and has no clinical validation.

## Application

Explore data quality, preprocessing, interactive experiments, model comparison, threshold simulation and prediction.

![Experimentation](screenshots/06_experience.png)
![Threshold simulation](screenshots/11_seuil.png)
![Prediction](screenshots/07_prediction.png)
![Data exploration](screenshots/02_distributions.png)

## Getting started

Extract the project and open a terminal in its root directory.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. To reproduce the experiments, run `python -m notebook` and open `ML.ipynb`. Full nested cross-validation can take considerable time. Interactive demonstrations are exploratory and separate from the saved scientific evaluations.

## Repository structure

- `app.py`: Streamlit interface
- `engine.py`: Machine Learning utilities
- `ML.ipynb`: scientific experiments
- `datasets/`: input data
- `resultats_v4/`: final experimental results
- `historique_v3/`: historical results
- `screenshots/`: application screenshots
- `MediStack_rapport.pdf` and `MediStack_presentation.pdf`: academic deliverables

## Data sources and publication notes

- [Early Stage Diabetes Risk Prediction](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset)
- [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
- Pima Diabetes: verify the exact original distribution and its redistribution terms before public release.

Verify redistribution permissions for all datasets and obtain team approval before publishing. No software license has been assigned without the authors' agreement.

## Team

Tasnim Ghorbel, Elaa Abidelli, Sirine Baraket, Naceur Ayech, Malek Bouderbala and Ali Boubaker. Supervisor: Malek Hedhli.
