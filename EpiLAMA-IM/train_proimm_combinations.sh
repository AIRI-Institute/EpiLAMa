python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_chem.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_dp.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_chem.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_dp.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_dp.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_chem_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_chem_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_dp_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_dp.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_chem_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_chem_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_dp_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_dp_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_chem_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/proliferationII_dataset_expnegs_nocd4episcore.csv \
    --mhcnuggets train_data/proimm/mhcnuggets_scores.csv \
    --il_scores train_data/proimm/il_scores.csv \
    --deeppeptide_probas train_data/proimm/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_dp_il.txt \
    --metric auc \
    --fold_group_col prot_id \
    -o trained/proimm/combinations/laml_allele_chem_dp_il.joblib \
	--overfitting_control

