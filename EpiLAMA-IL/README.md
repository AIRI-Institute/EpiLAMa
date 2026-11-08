# EpiLAMA-IL

EpiLAMA-IL predicts human IL2, IL4, IL10, and IFNG responses for epitopes using ESM-C 600M embeddings and the four pretrained LightAutoML models in `data/models/`.

## Environment

Create the main conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate EpiLAMA
```

For inference-only installation in an existing Python 3.12 environment:

```bash
pip install -r inference_requirements.txt
```

The first embedding run may download the `esmc_600m` checkpoint. A CUDA GPU is recommended, but CPU execution is supported.

## Inference

Run commands from the `EpiLAMA-IL` directory. The input can be comma- or tab-separated and must contain:

- `Protein ID`
- `Protein Seq`
- `Starting Position` (one-based, inclusive)
- `Ending Position` (one-based, inclusive)

`Epitope ID` and `Epitope Seq` are optional. Missing IDs are generated; a supplied epitope sequence is validated against the protein coordinates.

GPU:

```bash
python -m scripts.models.inference \
  --input examples/inference_input.csv \
  --output data/predictions/predictions.csv \
  --cuda 0
```

CPU:

```bash
python -m scripts.models.inference \
  --input examples/inference_input.csv \
  --output data/predictions/predictions.csv \
  --cpu
```

To reuse embeddings generated elsewhere, provide an uncompressed NumPy matrix with shape `N x 1152` in the same row order as the input:

```bash
python -m scripts.models.inference \
  --input input.csv \
  --embeddings embeddings.npy \
  --output predictions.csv
```

The output preserves all input columns and adds `Score_*` and `Prediction_*` columns for IL2, IL4, IL10, and IFNG. The default binary threshold is `0.5` and can be changed in `scripts/models/inference_config.yml`.

Ready-to-run input examples and additional commands are in [`examples/`](examples/README.md).

## Why inference uses embeddings only

All four bundled weights contain the feature schema `Component_0` through `Component_1151`. They do not contain AAC, AAP, or DPC feature names. The production inference pipeline therefore mean-pools the ESM-C representation over the epitope span and sends that same 1152-dimensional schema to each classifier, matching the model artifacts.

## Training

Generate ESM-C embeddings from a training table:

```bash
python -m scripts.models.extract_ESMC_embeddings \
  --input data/parent_epitopes/train.csv \
  --model-checkpoint esmc-600m \
  --output data/embeddings/train.hdf5
```

Then train with the current local training pipeline:

```bash
python -m scripts.models.train_lama_hierarchical_embeds \
  --input data/parent_epitopes/train.csv \
  --embeddings data/embeddings/train.hdf5 \
  --output data/predictions/training_run \
  --model-name EpiLAMA_IL \
  --stratified-group "Epitope ID"
```

Optional descriptor flags are `--aac`, `--aap`, and `--dpc`. Models trained with such flags require the same feature families at inference; the four bundled production weights do not.

## Data layout

- `data/external/`: source epitope tables
- `data/processed/`: intermediate tables
- `data/embeddings/`: generated embeddings
- `data/models/`: four bundled production weights
- `scripts/data/`: current preprocessing utilities from `EpiLAMA-local`
- `scripts/models/`: embedding extraction, training, and production inference
- `examples/`: complete CSV and minimal TSV inference inputs
