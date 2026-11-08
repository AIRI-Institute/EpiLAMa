import os
import re
import torch
import h5py
import yaml
import subprocess
import tempfile
import shutil
import itertools

import numpy as np
import pandas as pd

from collections import Counter
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold


LENGTH_LIMIT = 2048
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
DIPEPTIDES = [''.join(p) for p in itertools.product(AMINO_ACIDS, repeat=2)]

def load_config(path: Path = 'scripts/modeling/config.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg


def correct_epitopes_df(df: pd.DataFrame, truncate: bool = False, length_limit: int = LENGTH_LIMIT) -> pd.DataFrame:
    def process_row(row, truncate=truncate):
        seq = row['Protein Seq']
        start = row['Starting Position'] - 1
        end = row['Ending Position']
        epitope_seq = row['Epitope Seq'].replace('-', '')
        num_changes = row['Num changes']

        if truncate:
            seq = epitope_seq
            new_start = 0
            new_end = len(epitope_seq)
            row['Protein Seq'] = epitope_seq
            row['New Starting Position'] = new_start
            row['New Ending Position'] = new_end
            row['ID'] = f"{row['Protein ID']}|{row['Epitope ID']}|{start}|{end}|{new_start}|{new_end}"
            assert seq[new_start:new_end] == epitope_seq, f"{row['Epitope ID']} {row['Protein ID']}"
            assert len(seq) <= length_limit, f"{row['Epitope ID']} {row['Protein ID']}"
            return row

        if len(seq) > length_limit:
            epi_len = end - start
            context = length_limit - epi_len
            left = max(0, start - context // 2)
            right = min(len(seq), end + context // 2)
            new_start = start - left
            new_end = new_start + epi_len
            seq = seq[left:right]
        else:
            new_start = start
            new_end = end

        if num_changes > 0:
            seq = seq[:new_start] + epitope_seq + seq[new_end:]
            new_end = new_start + len(epitope_seq)

        if len(seq) > length_limit:
            epi_len = new_end - new_start + 1
            context = length_limit - epi_len
            left = max(0, new_start - context // 2)
            right = min(len(seq), new_end + context // 2)
            new_start -= left
            new_end = new_start + epi_len + 1
            seq = seq[left:right]

        assert seq[new_start:new_end] == epitope_seq, f"{row['Epitope ID']} {row['Protein ID']}"
        assert len(seq) <= length_limit, f"{row['Epitope ID']} {row['Protein ID']}"

        row['Protein Seq'] = seq
        row['New Starting Position'] = new_start
        row['New Ending Position'] = new_end
        row['ID'] = f"{row['Protein ID']}|{row['Epitope ID']}|{start}|{end}|{new_start}|{new_end}"
        return row

    return df.apply(process_row, axis=1)


def compute_ngram(sequence: str, n: int = 2) -> dict:
    """
    Compute Dipeptide Composition (DPC) frequencies for a given peptide sequence.

    Parameters:
        sequence (str): The input peptide sequence consisting of 1-letter amino acid codes.

    Returns:
        dict: A dictionary of dipeptide frequencies (values normalized by total number of dipeptides).
    """
    ngrams = [''.join(dp) for dp in itertools.product(AMINO_ACIDS, repeat=n)]
    ngram_counts = dict.fromkeys(ngrams, 0)

    total_ngrams = len(sequence) - n + 1
    if total_ngrams <= 0:
        return dict.fromkeys(ngrams, 0.0)

    for i in range(total_ngrams):
        ngram = sequence[i:i+n]
        if ngram in ngram_counts:
            ngram_counts[ngram] += 1

    # Normalize counts to get frequencies
    for ngram in ngram_counts:
        ngram_counts[ngram] /= total_ngrams

    return ngram_counts


def calculate_aac(sequence):
    """
    Calculate Amino Acid Composition (AAC) for a protein sequence.

    Parameters:
        sequence (str): Protein sequence using 20 standard amino acids.

    Returns:
        dict: Frequencies of each amino acid (keys are 'A', 'C', ..., 'Y').
    """
    sequence = sequence.upper()
    total_len = len(sequence)
    aa_counts = Counter(sequence)

    aac_vector = {aa: aa_counts.get(aa, 0) / total_len for aa in AMINO_ACIDS}
    return aac_vector


def calculate_aap(sequence, aap_scores):
    """
    Calculate AAP score for a protein sequence.
    """
    pairs = [sequence[i:i+2] for i in range(len(sequence) - 1)]

    pair_counts = Counter(pairs)
    total_pairs = len(pairs)

    aap_vector = {
        dp: (pair_counts.get(dp, 0) / total_pairs) * aap_scores.get(dp, 0.0)
        if total_pairs > 0 else 0.0
        for dp in DIPEPTIDES
    }

    return aap_vector



def save_nested_embeddings_hdf5(embeddings_dict: dict, output_path: Path, num_chunk: int | None = None):
    """
    Save nested embeddings dictionary (Source → ProteinID → EpitopeID → (start, end) → np.array) to HDF5.
    """
    output_path = Path(output_path)
    if num_chunk is not None:
        output_path = output_path.with_suffix(f'.{num_chunk}.hdf5')

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, 'w') as h5f:
        for protein_id, epitopes in embeddings_dict.items():
            for epitope_id, spans in epitopes.items():
                for (start, end), embedding in spans.items():
                    group_path = f"{protein_id}/{epitope_id}/{start}_{end}"
                    h5f.create_dataset(group_path, data=embedding.numpy())


def save_one_key_pt(embeddings_dict: dict, output_path: Path, num_chunk: int | None = None):
    """
    Save embeddings dictionary (Source → ProteinID → EpitopeID → (start, end) → np.array) to HDF5.
    """
    output_path = Path(output_path)
    if num_chunk is not None:
        output_path = output_path.with_suffix(f'.{num_chunk}.hdf5')

    output_path.parent.mkdir(parents=True, exist_ok=True)

    embeddings = {}
    for protein_id, epitopes in embeddings_dict.items():
        for epitope_id, spans in epitopes.items():
            for (start, end), embedding in spans.items():
                embeddings[epitope_id + f'_{start}_{end}'] = embedding

    torch.save(embeddings, output_path)


def find_best_threshold(y_true: list[float | int], y_scores: list[float]) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    optimal_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[optimal_idx]
    return best_threshold


def calculate_metrics(y_true, y_pred, y_scores):
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_scores),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def partial_auc(y_true, y_scores, max_fpr=0.1):
    """
    Calculate the partial AUC up to a specified FPR threshold.

    Parameters:
    y_true (array-like): True binary labels.
    y_scores (array-like): Target scores, can either be probability estimates or confidence values.
    max_fpr (float): Maximum False Positive Rate up to which the AUC is calculated.

    Returns:
    float: Partial AUC value.
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores)

    # Clip FPR and TPR at max_fpr
    if max_fpr < 1.0:
        stop = np.searchsorted(fpr, max_fpr, side="right")
        fpr = np.concatenate(([0], fpr[:stop], [max_fpr]))
        tpr = np.concatenate(([0], tpr[:stop], [tpr[stop - 1]]))

    partial_auc_value = auc(fpr, tpr) / max_fpr  # Normalize by max_fpr
    return partial_auc_value


def check_ambigious_epitopes(df: pd.DataFrame, target_name: str = 'Label'):
    ambigious_cases = df.groupby('Epitope ID')[target_name].nunique() > 1
    assert ambigious_cases.sum() == 0, f'{ambigious_cases.sum()} ambigious cases'


def expand_embeddings(df: pd.DataFrame, epitope_col='Epitope ID', embedding_col='Embedding') -> pd.DataFrame:
    df = df.reset_index(drop=True)
    columns = [embedding_col] if isinstance(embedding_col, str) else list(embedding_col)
    expanded_parts = []
    for column in columns:
        if column == 'Embedding':
            embedding_matrix = np.stack(df[column].values)
            component_columns = [f'Component_{i}' for i in range(embedding_matrix.shape[1])]
            embedding_df = pd.DataFrame(embedding_matrix, columns=component_columns)
            expanded_parts.append(embedding_df)
        else:
            expanded_parts.append(df[[column]])
    return pd.concat([df[[epitope_col]], *expanded_parts], axis=1)


def log_dataset_statistics(df: pd.DataFrame, target_name: str = 'Label', title: str = 'Train'):
    total = len(df)
    pos = df[target_name].sum()
    neg = total - pos

    print(f"""📊 {title} Dataset Statistics:
    - Total samples: {total}
    - Positive: {pos}
    - Negative: {neg}
    """)


def check_labels(df: pd.DataFrame, df_embedded: pd.DataFrame, target_name: str = 'Label'):
    counts_1 = df[target_name].value_counts()
    counts_2 = df_embedded[target_name].value_counts()

    diff_ones = counts_2.get(1, 0) - counts_1.get(1, 0)
    diff_zeros = counts_2.get(0, 0) - counts_1.get(0, 0)

    if diff_ones != 0 or diff_zeros != 0:
        raise ValueError(f"The difference in counts for class 0 is {diff_zeros} and for class 1 is {diff_ones}.")


def cluster_sequences_mmseqs(df, mmseq_path='', identity=0.9,
                             coverage=None, cov_mode=1, threads=8, memory=None,
                             output_cluster_col='cluster_id', cluster_id_type='rep_id',
                             temp_dir=None, cleanup=True, extra_params=None,
                             seq_col = 'Protein Seq'):

    if not shutil.which('mmseqs') and not os.path.exists(mmseq_path):
        raise RuntimeError("MMseqs2 not found.")
    if os.path.exists(mmseq_path):
        mmseq_cmd = mmseq_path
    else:
        mmseq_cmd = 'mmseqs'

    if seq_col == 'Protein Seq':
        df_seq = df[['Protein ID', seq_col]].drop_duplicates()
        ids_raw = df_seq['Protein ID'].astype(str)
    else:
        df_seq = df[['Epitope ID', seq_col]].drop_duplicates()
        ids_raw = df_seq['Epitope ID'].astype(str)

    ids_clean = [re.sub(r'[^\w\-]', '_', str(i)) for i in ids_raw]

    if len(set(ids_clean)) != len(ids_clean):
        raise ValueError("Seq ID is not unique")

    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="mmseqs_")
    else:
        os.makedirs(temp_dir, exist_ok=True)
        temp_dir = tempfile.mkdtemp(dir=temp_dir, prefix="mmseqs_")

    try:
        fasta_in = os.path.join(temp_dir, 'input.fasta')
        prefix_out = os.path.join(temp_dir, 'clusters')
        tmp_mmseqs = os.path.join(temp_dir, 'tmp_mmseqs')
        os.makedirs(tmp_mmseqs, exist_ok=True)

        with open(fasta_in, 'w') as f:
            for clean_id, seq in zip(ids_clean, df_seq[seq_col]):
                if not isinstance(seq, str) or not seq.strip():
                    raise ValueError(f"Empty or incorrecr sequence {clean_id}")
                f.write(f'>{clean_id}\n{seq}\n')

        cmd = [
            mmseq_cmd, 'easy-cluster',
            fasta_in,           
            prefix_out,         
            tmp_mmseqs,        
            '--min-seq-id', str(identity),
            '--threads', str(threads)
        ]

        if coverage is not None:
            cmd.extend(['-c', str(coverage), '--cov-mode', str(cov_mode)])

        if memory is not None:
            cmd.extend(['--split-memory', f'{memory}G'])

        if extra_params:
            cmd.extend(extra_params)

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"MMseqs finished with error :\n{e.stderr}")

        cluster_file = prefix_out + '_cluster.tsv'
        if not os.path.exists(cluster_file):
            raise RuntimeError(f"File for {cluster_file} not found.")

        rep_map = {}
        with open(cluster_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    rep, member = parts[0], parts[1]
                    rep_map[member] = rep

        if cluster_id_type == 'rep_id':
            df_seq[output_cluster_col] = [rep_map.get(clean_id, None) for clean_id in ids_clean]
        elif cluster_id_type == 'int':
            unique_reps = sorted(set(rep_map.values()))
            rep_to_int = {rep: idx for idx, rep in enumerate(unique_reps)}
            df_seq[output_cluster_col] = [rep_to_int.get(rep_map.get(clean_id), None) for clean_id in ids_clean]
        else:
            raise ValueError("cluster_id_type should be 'rep_id' or 'int'.")

        if not cleanup:
            print(f"Temporary files save in : {temp_dir}")
        if seq_col == 'Protein Seq':
            df = df.merge(df_seq, on = ['Protein ID', seq_col])
        else:
            df = df.merge(df_seq, on = ['Epitope ID', seq_col])
        print(df.head())
        return df

    finally:
        if cleanup and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


def stratified_group_k_fold_split(df, k=5, target_name='Label',
                                  group_col='Epitope ID', random_state=42,
                                  mmseq_path='', identity=0.99,
                                  seq_col = 'Protein Seq'):
    """
    Perform stratified group k-fold split on a DataFrame.
    df has columns: IL-X release, Epitope ID, Component_i

    Parameters:
        df (pd.DataFrame): The input dataframe.
        k (int): Number of folds.
        target_col (str): Name of the target column for stratification.
        group_col (str): Name of the group column to keep grouped.

    Returns:
        train_dfs (List[pd.DataFrame]): List of training DataFrames.
        test_dfs (List[pd.DataFrame]): List of testing DataFrames.
    """
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
    train_dfs, test_dfs = [], []

    X = df.drop(columns=[target_name])
    y = df[target_name]
    if group_col == 'Cluster ID':
       df = cluster_sequences_mmseqs(df, mmseq_path,
        output_cluster_col='Cluster ID', identity=identity,
        seq_col=seq_col)

    groups = df[group_col]
    test_indices = []

    for train_idx, test_idx in sgkf.split(X, y, groups):
        test_indices.append(test_idx)
        train_dfs.append(df.iloc[train_idx].reset_index(drop=True))
        test_dfs.append(df.iloc[test_idx].reset_index(drop=True))

    return train_dfs, test_dfs
