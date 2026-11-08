python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_chem.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_dp.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_chem.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_dp.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_dp.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_chem_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_chem_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_dp_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_dp.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_chem_dp.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_chem_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_dp_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_chem_dp_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_chem_dp_il.joblib \
	--overfitting_control

python epilama_im_train.py \
    -i train_data/cd4_traintest_test.csv \
    --mhcnuggets train_data/cd4episcore/mhcnuggets_scores.csv \
    --il_scores train_data/cd4episcore/il_scores.csv \
    --deeppeptide_probas train_data/cd4episcore/deeppeptide_probas.pkl \
    --score_names train_data/scores_files/scores_allele_chem_dp_il.txt \
    --metric average_precision_score \
    --fold_group_col cluster_0.3 \
    -o trained/cd4episcore_tt/combinations/laml_allele_chem_dp_il.joblib \
	--overfitting_control

