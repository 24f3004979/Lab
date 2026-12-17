# Repository Inventory

## Audit summary

This inventory describes work that exists in the LAB repository. It does not infer metrics or conclusions that are not documented in the source.

## Foundations

| Item | Status | Executable | Documentation | Location |
|---|---|---|---|---|
| Neural foundations | Learning | Notebook | In-notebook Markdown | `experiment/notebooks/NeuralFoundations.ipynb` |
| Convolution fundamentals | Learning | Notebook | In-notebook Markdown | `experiment/notebooks/convolutions.ipynb` |
| Deep learning notes | Documented | No direct runner | Markdown | `experiment/docs/DeepLearning.md` |
| RNN notes | Documented | No direct runner | Markdown | `experiment/docs/RNN.md` |
| Data handling notes | Documented | No direct runner | Markdown | `experiment/docs/DataHandle.md` |

## Models and artifacts

| Name | Category | Reusable artifact | Execution status | Location |
|---|---|---|---|---|
| Satellite classifier | Computer vision | Pickle artifact | Static / adapter available in original app | `experiment/models/Satellite-Classifier-model.pkl` |
| Digit pipeline | Computer vision | Joblib pipeline | Artifact documented | `experiment/notebooks/digit_pipeline.joblib` |
| Churn network | Tabular learning | PyTorch state | Artifact documented | `experiment/models/ChurnPredictionModel.pth` |
| Sentiment LSTM | Natural language | PyTorch state | Artifact documented | `experiment/notebooks/sentiment_lstm.pth` |
| CNN generator | Generative | PyTorch state | Artifact documented | `experiment/models/CNN_generator.pth` |
| CNN discriminator | Generative | PyTorch state | Artifact documented | `experiment/models/CNN_discriminators.pth` |
| MLP generator | Generative | PyTorch state | Artifact documented | `experiment/models/MLPGenerator.pth` |
| MLP discriminator | Generative | PyTorch state | Artifact documented | `experiment/models/MLPDiscriminator.pth` |

### Inference readiness

The showcase has local-only adapters for satellite classification, digit recognition, churn scoring, sentiment classification, and CNN face generation. Satellite pickle and digit joblib loading are disabled by default and require explicit local trust opt-ins. Churn inference requires 11 already-transformed numeric values because the fitted notebook transformer was not saved.

Brain MRI, workspace price-tier, and stock RNN/LSTM projects have no saved trained model artifacts in the repository; the showcase reports those as unavailable rather than generating placeholder predictions.

## Experiments

The showcase registry includes the following 13 experiment records:

- Neural Foundations
- Convolution Fundamentals
- Digit Recognition
- NLP Foundations
- Satellite Image Classification
- Brain MRI Binary Classification
- Customer Churn Neural Network
- Generative Face Images
- RNN vs LSTM
- Workspace Price-Tier Prediction
- Sentiment Analysis
- Pandas Foundations
- scikit-learn Preprocessing

## Projects

Eight project records are derived from notebook and application directories: Antariksha Chakshu, Brain MRI Exploration, Customer Churn, Face Generation, Sentiment Sequence Models, Digit Recognition, Workspace Price Tier, and RNN vs LSTM.

## Tools

- `experiment/Apps/satellite_app.py`: read-only Streamlit application implementation.
- `experiment/notebooks/tools/pandas.ipynb`: learning-oriented pandas notebook.
- `experiment/notebooks/tools/sklearn.ipynb`: preprocessing and scikit-learn notebook.

## Datasets

The repository contains image, tabular, text, and market-data resources under `experiment/data/` and `experiment/notebooks/`. Dataset directories are linked from source and documentation records only; the showcase does not copy or expose large dataset contents.
