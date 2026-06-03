# fifa2026_predictor
Building an ML model to predict the FIFA 2026 World Cup winner.

## Overview
This project uses historical international football results to build a machine learning model capable of predicting the outcome of the 2026 FIFA World Cup. It involves data preprocessing, feature engineering (including Elo ratings), model training, and tournament simulation.

## Project Structure
- `data/`: Contains raw and processed datasets.
- `notebooks/`: Jupyter notebooks for data exploration, feature engineering, modeling, and results visualization.
- `src/`: Python source code for data loading, feature engineering, modeling, and tournament simulation.
- `tests/`: Unit tests for the pipeline.
- `models/`: Saved model artifacts.
- `outputs/`: Generated simulation results and win probabilities.

## Setup
1. Create a virtual environment:
   ```bash
   python -m venv venv
   # On Mac/Linux:
   source venv/bin/activate  
   # On Windows:
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
- Run the Jupyter notebooks in `notebooks/` in sequential order to understand the data modeling process step-by-step.
- Execute the scripts in `src/` to run pipelines directly or simulate the tournament once the model is trained.

