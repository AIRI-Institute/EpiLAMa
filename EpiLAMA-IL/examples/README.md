# Inference examples

Run these commands from the `EpiLAMA-IL` directory.

`inference_input.csv` demonstrates the complete schema with optional epitope IDs and sequences:

```bash
python -m scripts.models.inference \
  --input examples/inference_input.csv \
  --output examples/predictions.csv \
  --cuda 0
```

`inference_output.csv` is the actual output produced from this input by ESM-C 600M and the four bundled models during the local verification run.

CPU-only execution:

```bash
python -m scripts.models.inference \
  --input examples/inference_input.csv \
  --output examples/predictions.csv \
  --cpu
```

`inference_input_minimal.tsv` contains ten rows and only the four required columns. The delimiter is detected automatically:

```bash
python -m scripts.models.inference \
  --input examples/inference_input_minimal.tsv \
  --output examples/predictions_minimal.csv \
  --cuda 0
```

The start and end coordinates are one-based and inclusive. The output adds scores and binary predictions for `il2_human`, `il4_human`, `il10_human`, and `ifng_human`.
