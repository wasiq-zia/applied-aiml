# Experiment Model Lab

A self-contained Streamlit app for trying common prediction models and matrix tools on sample data or your own files. The page is meant for beginners and for users who want to change preparation, regularization, and model settings.

## What you can do

- Load a sample table, a built-in public dataset, or your own CSV
- Choose whether to prepare the data and whether to apply regularization
- Run regression, classification, neural-net, or sequence models
- Read scores, charts, and a short written analysis
- Use the matrix workbench for arithmetic, type checks, rank, null space, inverse, REF, RREF, and Ax = b

Each run fits the selected algorithm on the loaded data.

## Run locally

```powershell
cd c:\Projects\applied-aiml
pip install -r experiment-model-lab\requirements.txt
streamlit run experiment-model-lab\app.py
```

## Streamlit Community Cloud

Create a separate app from this repository. Set **Main file path** to:

`experiment-model-lab/app.py`

Leave any existing apps pointed at their current entry files.
