# EpiLAMA-IM

EpiLAMA-IM is an immunogenicity prediction model.

## Environment
To run EpiLAMA-IM, create an environment using the following script:

```bash
source create_environment.sh
```

## Training

Scores for ProIMM<sub>H</sub> and CD4Episcore train and test datasets described in the paper are already pre-computed and stored in `train_data/`. To run training on another dataset, first generate the necessary scores:

```bash
python calculate_scores.py --input_file train_data/proliferationII_dataset_expnegs_nocd4episcore.csv --output_dir train_data/proimm

python calculate_scores.py --input_file train_data/cd4_train_test.csv --output_dir train_data/cd4episcore/ --cuda_device 1
```

To train the best model trained on ProIMM<sub>H</sub> described in the paper run:
```bash
python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_il.txt \
    --metric auc \
    --overfitting_control \
    -o trained/proimm/laml_allele_chem_il.joblib
```

To train the best model trained on CD4Episcore train+test described in the paper run:
```bash
python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_il.txt \
    --metric average_precision_score \
    --overfitting_control \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/laml_allele_chem_il.joblib
```

To run ablation experiments with all possible combinations of groups of scores:
```bash
source train_proimm_combinations.sh
source train_cd4episcore_tt_combinations.sh
```

## Inference

To run a pre-trained model on another dataset, calculate external scores first (via `calculate_scores.py`), and then run inference using the following commands:

```bash
python epilama_im_inference.py \
    -i test_data/proliferationII_dataset_expnegs_nocd4episcore_test.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --model trained/proimm/laml_allele_chem_il.joblib \
    --target_col "immuno_target" \
    -o test_data/proimm_test_results.csv
```

Model weights for models reported in the paper should be downloaded and placed in the `trained/` folder first:

```bash
wget -P trained/ LINK/TO/MODEL.joblib
```