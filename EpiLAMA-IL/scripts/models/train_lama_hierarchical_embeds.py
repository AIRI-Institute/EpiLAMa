from pathlib import Path
from collections import defaultdict
import h5py
import argparse
import json

import pandas as pd

from lightautoml.automl.presets.tabular_presets import TabularAutoML
from lightautoml.tasks import Task as LAMLTTask
from imblearn.over_sampling import ADASYN, SMOTE
from scripts.models.utils import calculate_metrics, expand_embeddings, \
                                   log_dataset_statistics, check_labels, \
                                   stratified_group_k_fold_split,\
                                   check_ambigious_epitopes,\
                                   calculate_aac, compute_ngram, calculate_aap



class EmbeddingsLoader:
    def __init__(self, path_embeddings: Path, multiple_embeddings: bool):
        self.path_embeddings = path_embeddings
        self.multiple_embeddings = multiple_embeddings

    @staticmethod
    def load_nested_embeddings_hdf5(path_embeddings: Path) -> dict:
        with h5py.File(path_embeddings, 'r') as h5f:
            embeddings = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
            for protein_id in h5f:
                for epitope_id in h5f[protein_id]:
                    for span in h5f[protein_id][epitope_id]:
                        start, end = map(int, span.split('_'))
                        embedding = h5f[protein_id][epitope_id][span][()]
                        embeddings[protein_id][epitope_id][(start, end)] = embedding
        return embeddings

    @staticmethod
    def embeddings_dict_to_df_hierarchical(embeddings_dict: dict) -> pd.DataFrame:
        """Converts hierarchical embeddings dict (with UNIPROT/NCBI) to flat dataframe"""
        data = []
        for protein_id in embeddings_dict:
            for epitope_id in embeddings_dict[protein_id]:
                for (start, end), embedding in embeddings_dict[protein_id][epitope_id].items():
                    data.append({
                        'Protein ID': protein_id,
                        'Epitope ID': int(epitope_id),
                        'Starting Position': start + 1,  # back to 1-based indexing
                        'Ending Position': end,
                        'Embedding': embedding
                    })
        return pd.DataFrame(data)


    def make_df(self) -> pd.DataFrame:
        if self.multiple_embeddings:
            directory = self.path_embeddings.parent
            stem = self.path_embeddings.stem
            files = [f for f in directory.glob(stem + "*") if f.is_file()]
            embeddings_dfs = []
            for file in files:
                embeddings_dict = self.load_nested_embeddings_hdf5(file)
                embeddings_df = self.embeddings_dict_to_df_hierarchical(embeddings_dict)
                embeddings_dfs.append(embeddings_df)
            embeddings_df = pd.concat(embeddings_dfs, ignore_index=True)
        else:
            embeddings_dict = self.load_nested_embeddings_hdf5(self.path_embeddings)
            embeddings_df = self.embeddings_dict_to_df_hierarchical(embeddings_dict)

        return embeddings_df.drop_duplicates(subset=['Epitope ID', 'Protein ID', 
                                                     'Starting Position', 'Ending Position'])


class DataFormer:
    def __init__(self, parented_df: pd.DataFrame, embeddings_df: pd.DataFrame,
        subset_duplicates):
        self.parented_protein = parented_df[['Epitope ID', 'Epitope Seq', 'Protein ID', 'Starting Position',
                                             'Ending Position', 'Protein Seq',
                                             'Label']].dropna(subset=['Protein ID'])
        self.parented_protein.drop_duplicates(subset=subset_duplicates, inplace=True)
        assert self.parented_protein.duplicated().sum() == 0

        self.descriptors = self.parented_protein[['Epitope ID', 'Epitope Seq']].drop_duplicates().reset_index(drop=True)

        self.embeddings_df = pd.merge(self.parented_protein,
                                      embeddings_df[['Epitope ID', 'Protein ID', 'Embedding']]\
                                             .drop_duplicates(subset=['Epitope ID', 'Protein ID']),
                                      on=['Epitope ID', 'Protein ID'],
                                      validate='one_to_one')[['Epitope ID', 'Label', 'Embedding']]
        assert self.embeddings_df['Epitope ID'].nunique() == self.parented_protein['Epitope ID'].nunique(),\
         f'{self.embeddings_df["Epitope ID"].nunique()} != {self.parented_protein["Epitope ID"].nunique()}'


    def compute_features(self, fn, feature_name, *args, **kwargs):
        data_dict = {}
        for idx, sequence in enumerate(self.descriptors["Epitope Seq"]):
            features_seq = fn(sequence, *args, **kwargs)
            data_dict[idx] = features_seq

        res = pd.DataFrame.from_dict(data_dict, orient='index')
        res.rename(columns={col: f'{feature_name}_{col}' for col in res.columns}, inplace=True)
        return res

    def calculate_descriptors(self, aac=False, aap=False, dpc=False, aap_scores=None):
        aap_scores = aap_scores or {}
        if aac:
            print('Calculate AAC descriptors')
            aac_features_df = self.compute_features(calculate_aac, 'aac')
            self.descriptors = pd.concat([self.descriptors, aac_features_df],
                                            axis=1).reset_index(drop=True)
        if dpc:
            print('Calculate DPC descriptors')
            dpc_features_df = self.compute_features(compute_ngram, 'dpc', n=2)
            self.descriptors = pd.concat([self.descriptors, dpc_features_df],
                                            axis=1).reset_index(drop=True)
        if aap:
            print('Calculate AAP descriptors')
            aap_features_df = self.compute_features(calculate_aap, 'aap',
            aap_scores=aap_scores)
            self.descriptors = pd.concat([self.descriptors, aap_features_df],
                                            axis=1).reset_index(drop=True)

    def combine_features(self):
        self.features_df = pd.merge(self.embeddings_df, self.descriptors,  on = 'Epitope ID')
        assert self.features_df.shape[0] == self.features_df['Epitope ID'].nunique(),\
        print(self.features_df.shape[0], self.features_df['Epitope ID'].nunique())


def balance_data(train_df, target_name='Label', class_balancer=SMOTE, random_state=42):
    """
    Class balansing with ADASYN or SMOTE.
    """
    X_train, y_train = train_df.drop(columns=[target_name]), train_df[target_name]
    balancer = class_balancer(random_state=random_state)
    X_resampled, y_resampled = balancer.fit_resample(X_train, y_train)
    train_df_balanced = pd.concat([X_resampled, y_resampled], axis=1)
    return train_df_balanced


def train_model(train_df, target_name='Label', model_name=None, n_threads=8, n_folds=5, 
                timeout=3600000, random_state=42, cv_id=0):
    task = LAMLTTask('binary')
    roles = {'target': target_name}

    automl = TabularAutoML(
        task=task,
        timeout=timeout,
        cpu_limit=n_threads,
        reader_params={'n_jobs': n_threads, 'cv': n_folds, 'random_state': random_state},
    )

    if model_name:
        repo_root = Path(__file__).resolve().parents[2]
        models_dir = repo_root / 'data' / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        path_to_save = str(models_dir / f'{model_name}_{cv_id}.joblib')
    else:
        path_to_save = None
    automl.fit_predict(train_df, roles=roles, verbose=1, path_to_save=path_to_save)
    return automl


def evaluate_model(model, test_df, target_name='Label'):
    y_true = test_df[target_name]
    y_scores = model.predict(test_df).data.flatten()
    y_pred = (y_scores > 0.5).astype(int)
    return calculate_metrics(y_true, y_pred, y_scores), y_scores


def cross_validate_model(target_df: pd.DataFrame,
                         embeddings_df: pd.DataFrame,
                         output_path: str = './',
                         k: int = 5,
                         model_name='EpiLama',
                         target_name: str = 'Label',
                         group_col: str | list[str] = None,
                         subset_duplicates: list[str] | str = None,
                         balance_method=None,
                         mmseq_path='',
                         identity=0.99,
                         aac=False,
                         aap=False,
                         dpc=False,
                         aap_scores=None,
                         seq_col = 'Protein Seq') -> None:

    former_ds = DataFormer(target_df, embeddings_df, subset_duplicates)

    train_dfs, test_dfs = stratified_group_k_fold_split(former_ds.parented_protein,
                                                        k=k, 
                                                        target_name=target_name, 
                                                        group_col=group_col,
                                                        mmseq_path=mmseq_path,
                                                        identity=identity,
                                                        seq_col=seq_col)

    with open(f'{output_path}/{model_name}_folds_ds.json', 'w') as json_file:
        json.dump({'df_train': [df.to_dict() for df in train_dfs],
         'df_test': [df.to_dict() for df in test_dfs]},
          json_file, indent=4)

    former_ds.calculate_descriptors(aac=aac, aap=aap, dpc=dpc, aap_scores=aap_scores)
    former_ds.combine_features()

    print(f"Starting {k}-fold cross-validation...")
    fold_metrics = []
    for fold_idx in range(k):
        print(f"\n{'=' * 50}")
        print(f"Fold {fold_idx + 1}/{k}")
        print(f"{'=' * 50}")

        train_df_ids = train_dfs[fold_idx]['Epitope ID'].tolist()
        test_df_ids = test_dfs[fold_idx]['Epitope ID'].tolist()


        train_df = former_ds.features_df[former_ds.features_df['Epitope ID'].isin(train_df_ids)].copy()
        test_df = former_ds.features_df[former_ds.features_df['Epitope ID'].isin(test_df_ids)]\
                     .drop_duplicates(subset='Epitope ID').copy()
        descriptor_columns = sorted(
            set(train_df.columns) - {'Epitope ID', 'Epitope Seq', 'Label', 'Embedding'}
        )
        features_cols = ['Embedding', *descriptor_columns]
        print(f"Feature columns cols to train models: {','.join(features_cols)}")

        train_df_embedded = expand_embeddings(train_df, 
                                              epitope_col='Label', 
                                              embedding_col=features_cols)
        test_df_embedded = expand_embeddings(test_df,
                                             epitope_col='Label', 
                                             embedding_col=features_cols)

        check_labels(train_df, train_df_embedded)
        check_labels(test_df, test_df_embedded)

        print(f"Initinal Dataset shape for fold {fold_idx}", train_df.shape, test_df.shape)

        if balance_method == 'smote':
            train_df_embedded = balance_data(train_df_embedded, 
                target_name=target_name, 
                class_balancer=SMOTE)

        elif balance_method == 'adasyn':
            train_df_embedded = balance_data(train_df_embedded, 
                                             target_name=target_name, 
                                             class_balancer=ADASYN)

        log_dataset_statistics(train_df_embedded, 
                               target_name='Label',
                            title=f'Train_fold{fold_idx} after {balance_method}')
        model = train_model(train_df_embedded, model_name=model_name, cv_id=fold_idx)
        metrics, y_scores = evaluate_model(model, test_df_embedded)
        with open(f'{output_path}/CV_{model_name}_{fold_idx}_pred.json', 'w') as json_file:
            json.dump({'df': test_df_embedded.to_dict(),
             'y_scores': y_scores.tolist()}, json_file, indent=4)
        fold_metrics.append(metrics)


    metrics_df = pd.DataFrame(fold_metrics)
    summary_df = pd.DataFrame({
        'mean': metrics_df.mean(),
        'std': metrics_df.std(),
        'var': metrics_df.var()
    })
    print(summary_df)


def main():
    parser = argparse.ArgumentParser(description="Train EpiLama-IL model")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to the input csv file")
    parser.add_argument("--embeddings", type=str, required=True, help="Path to precomute embeddings")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to output dir")
    parser.add_argument("--model-name", type=str, default='EpiLama', help="Suffix for results file")
    parser.add_argument("--stratified-group", type=str, required=True, default='Epitope ID',
                        help="Name of column to k-fold stratification.  Set 'Cluster ID' to make groups by mmseq2 using protein sequence")
    parser.add_argument("--identity", type=float, default=0.99, help="Sequence similarity threshold for cluster construction")
    parser.add_argument("--mmseq-path", type=str, required=False,  default='',
        help="Path to mmseq2 programm, if you choose Cluster ID column and mmseq2 not in PATH")
    parser.add_argument("--balance-method", type=str, required=False, help="Balance data method: SMOTE or ADASYN")
    parser.add_argument("--multiple-embeddings", action="store_true")
    parser.add_argument("--seq-col", default='Protein Seq', 
                        help='Name of columns with protein sequence to make clusterization, if you want to use Cluster ID columns')
    parser.add_argument("--aac", action="store_true", default=False)
    parser.add_argument("--aap", action="store_true", default=False)
    parser.add_argument("--dpc", action="store_true", default=False)
    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)

    target_df = pd.read_csv(args.input)
    check_ambigious_epitopes(target_df)
    path_embeddings = Path(args.embeddings)
    embeddings_df = EmbeddingsLoader(path_embeddings, args.multiple_embeddings).make_df()

    cross_validate_model(target_df,
                         embeddings_df,
                         group_col=args.stratified_group,
                         subset_duplicates=['Epitope ID'],
                         output_path=args.output,
                         model_name=args.model_name,
                         balance_method=args.balance_method,
                         mmseq_path=args.mmseq_path,
                         identity=args.identity,
                         aap=args.aap,
                         aac=args.aac,
                         dpc=args.dpc,
                         seq_col=args.seq_col
                        )


if __name__ == "__main__":
    main()
