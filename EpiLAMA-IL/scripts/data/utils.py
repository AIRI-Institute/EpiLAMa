import hashlib
import pandas as pd
import numpy as np
from Bio import SeqIO


def change_types(df, columns=["Epitope ID"]):
    for col in columns:
        df[col] = df[col].astype(str)
    return df


def filter_mhc_class(df, column_name='MHC Class', mhc_class='II'):
    return df[df[column_name] == mhc_class]


def filter_by_length(df, column_name='Epitope Seq', min_length=13, max_length=25):
    length = df[column_name].apply(len)
    return df[(length >= min_length) & (length <= max_length)]


def filter_host(df, host_column='Host', host='Homo sapiens (human)'):
    return df[df[host_column] == host]


def select_cytokine_class(df, column_name='IL-4 release'):
    df = df[df[column_name].notna()]
    return df


def filter_cytokine_class(df, column_name='Response measured', cytokine_class='IL-4 release'):
    df = df[df[column_name] == cytokine_class]
    return df


def filter_canonical_amino_acids(df: pd.DataFrame, column_name: str = "Epitope Seq") -> pd.DataFrame:
    def valid_sequence(sequence: str) -> bool:
        valid_amino_acids = "SNYLRQDPMFCEWGTKIVAH"
        return all(char in valid_amino_acids for char in sequence)

    df = df[df[column_name].apply(valid_sequence)]
    return df


def parse_fasta_to_dict(file_path: str) -> dict[str, str]:
    fasta_dict = {}
    # Parse the FASTA file and print details
    for record in SeqIO.parse(file_path, "fasta"):
        fasta_dict[record.id] = str(record.seq)
    return fasta_dict


def remove_ambiguous_epitopes(df: pd.DataFrame) -> pd.DataFrame:
    """Remove epitopes that have conflicting labels within the same host."""
    # Find all (Epitope ID, Response measured, Host) combinations with multiple unique Labels
    ambiguous_combinations = (
        df.groupby(['Epitope ID', 'Response measured'])['Label']
        .nunique()
        .gt(1)
    )

    # Convert index Series to set of tuples for fast lookup
    ambiguous_combinations = set(ambiguous_combinations[ambiguous_combinations].index)

    # Create mask: True if row belongs to an ambiguous combination
    ambiguous_mask = df.set_index(['Epitope ID', 'Response measured']).index.isin(ambiguous_combinations)

    # Remove all such rows
    cleaned_df = df.loc[~ambiguous_mask].copy()

    # Verification check
    label_counts = (
        cleaned_df.groupby(['Epitope ID', 'Response measured'])['Label']
        .nunique()
    )
    assert (label_counts == 1).all(), "Error in cleaning process"
    return cleaned_df


def get_mappers_epitopes(path_csv='data/external/tcell_full_v3_processed_extended.csv'):
    """Return stable ID/sequence mappings used by BLAST post-processing."""
    df = pd.read_csv(path_csv, usecols=['Epitope ID', 'Epitope Seq'])
    id_to_sequence = pd.Series(df['Epitope Seq'].values, index=df['Epitope ID']).to_dict()
    sequence_to_id = pd.Series(df['Epitope ID'].values, index=df['Epitope Seq']).to_dict()
    return id_to_sequence, sequence_to_id


def seq_hash_int64(sequence: str) -> np.int64:
    """Create a deterministic non-negative int64 identifier for a sequence."""
    digest = hashlib.blake2b(sequence.encode('utf-8'), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder='big', signed=False)
    return np.int64(value & ((1 << 63) - 1))
