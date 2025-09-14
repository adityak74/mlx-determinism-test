# MLX vs Ollama Determinism Experiment

## Overview

This repository contains experiments to compare the determinism of batched requests using MLX and Ollama at temperature 0. The goal is to determine if repeated runs with the same prompt and model yield identical results, indicating deterministic behavior.

## Structure

- `mlx_experiments/` — Contains scripts for MLX batching tests.
- `ollama_experiments/` — Contains scripts for Ollama batching tests and similarity checks.
- `results/` — Stores output CSV files from experiments.
- `.gitignore` — Excludes virtual environments, results, and other unnecessary files from version control.

## How to Run

1. Set up your Python environment (recommended: use `venv`).
2. Install required packages (see individual script requirements).
3. Run the experiment scripts in `mlx_experiments/` and `ollama_experiments/`.
4. Results will be saved as CSV files in the `results/` folder.

## Experiment Details

- **Ollama**: Sends 100 requests with the same prompt to the model at temperature 0, saving responses to CSV.
- **MLX**: (Add details about MLX batching test here.)
- **Goal**: Check if outputs are identical across runs, indicating deterministic inference.

## Notes

- Make sure Ollama and MLX are properly installed and configured.
- Update the README with MLX experiment details as needed.

---
