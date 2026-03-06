# Data Mining Assignment 1

This repository contains the code and outputs for the frequent pattern mining assignment on the online grocery dataset.

## Structure

- `data/`: source CSV files provided with the assignment
- `src/run_analysis.py`: end-to-end analysis pipeline for Tasks 1, 2a, and 2b
- `outputs/`: generated tables, figures, and reduced samples
- `Overleaf-uantwerpenreport/`: final report source for Overleaf

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Generate the analysis outputs:

```powershell
.\.venv\Scripts\python src\run_analysis.py
```

## Notes

- Keep the raw CSV files out of the hosted git repository. They stay local in `data/`.
- The final report source is in `Overleaf-uantwerpenreport/`. Compile `main.tex` in Overleaf and add your hosted repository URL there.
