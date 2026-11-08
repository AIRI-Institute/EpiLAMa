import re
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

from .utils import parse_fasta_to_dict


def find_all_substrings(subseq: str, sequence: str) -> list[int]:
    """Return all start indices where subseq occurs in sequence (overlapping)."""
    return [m.start() for m in re.finditer(f'(?={re.escape(subseq)})', sequence)]


def filter_matched_epitopes(df: pd.DataFrame, seq_data: dict[str, str], 
                            sequence_column: str = 'Epitope Seq') -> pd.DataFrame:
    matched_rows = []
    not_found_ids = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Matching against database sequence"):
        protein_id = row['protein_id']
        epitope_seq = row[sequence_column].replace('-', '')
        start_org = row['Starting Position']

        if pd.isna(protein_id):
            continue

        protein_seq = seq_data.get(protein_id)

        if not protein_seq:
            not_found_ids.append(protein_id)
            continue

        matches = find_all_substrings(epitope_seq, protein_seq)
        if len(matches) != 0:
            if start_org is not None:
                dist = list(abs(np.array(matches) - start_org - 1))
                start_idx = matches[dist.index(min(dist))] + 1
            else:
                start_idx = matches[0] + 1
            # for start_idx in matches: #if you need all matches
            #   satrt_idx += 1
            row_data = {
                'protein_id': protein_id,
                'Epitope ID': row['Epitope ID'],
                sequence_column: epitope_seq,
                'Starting Position': start_idx,
                'Ending Position': start_idx + len(epitope_seq) - 1,
                'Protein Seq': protein_seq
            }
            matched_rows.append(row_data)

    with open('./missing_proteins.txt', 'a') as f:
        for pid in set(not_found_ids):  # set() — чтобы избежать повторов
            f.write(f"{pid}\n")

    return pd.DataFrame(matched_rows)


def deduplicate_by_antigen_sequence(df: pd.DataFrame, seq_dict: dict) -> pd.DataFrame:
    """
    Remove duplicates where different database IDs map to the same protein sequence.
    Rows with missing protein sequences are left untouched.

    Parameters:
        df: DataFrame with columns ['Epitope ID', 'Epitope Seq', 'Starting Position', 'Ending Position']
        seq_dict: Mapping protein_id -> protein sequence

    Returns:
        DataFrame deduplicated by (Epitope ID, Epitope Seq, Starting Position, Ending Position, Protein Seq)
    """

    # Add protein sequence column
    df['Protein Seq'] = df['protein_id'].map(seq_dict)
    mask = df['Protein Seq'].notna()
    dedup = df[mask].drop_duplicates(
        subset=['Epitope ID', 'Epitope Seq', 'Starting Position', 'Ending Position', 'Protein Seq']
    )

    # Keep rows with NA unchanged
    result = pd.concat([dedup, df[~mask]], ignore_index=True)

    # Drop helper column
    # result = result.drop(columns='Protein Seq')

    return result


def postprocess(parented_matched) -> pd.DataFrame:

    # Example post-processing hook; currently keeps all rows
    parented_matched = parented_matched.copy()

    parented_matched['from_blast'] = False

    parented_matched[['Num changes']] = 0
    return parented_matched



def index_epitopes(df: pd.DataFrame, sequences: dict):
    base_df = df[['Epitope ID', 'Epitope Seq', 'protein_id', 'Starting Position', 'Ending Position']].drop_duplicates().copy()
    base_df = deduplicate_by_antigen_sequence(base_df, sequences)
    parented_df = filter_matched_epitopes(base_df, sequences).drop_duplicates()
    output_df = postprocess(parented_df)

    return output_df


def main():
    parser = argparse.ArgumentParser(description="Index epitopes by matching them to parent protein sequences")
    parser.add_argument("--input", "-i", required=False, default="data/processed/base_tcell_data_ifng.csv",
                        help="Path to processed epitopes CSV")
    parser.add_argument("--output", "-o", required=False, default="data/parent_epitopes/base_tcell_data_ifng.csv",
                        help="Path to output parented epitopes CSV")
    parser.add_argument("--fasta", required=False, default="data/external/sequences.fasta",
                        help="Path to FASTA with protein sequences")
    parser.add_argument("--add-unparented", action="store_true", help="Append unmatched epitopes using fallback rules")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_df = pd.read_csv(input_path)
    print(f'Input dataset: {input_df.shape}')
    prot_sequences = parse_fasta_to_dict(Path(args.fasta))

    output_df = index_epitopes(input_df, prot_sequences)
    print(f'Index Epitope df: {output_df.shape}')
    epi_label = input_df[['Epitope ID', 'protein_id', 'Label']].drop_duplicates()
    print(f'Index Epitope-Label df: {epi_label.shape}')
    output_df = pd.merge(output_df, epi_label, on = ['Epitope ID', 'protein_id'])
    print(f'Final epitope df: {epi_label.shape}')
    output_df.rename(columns={'protein_id': 'Protein ID'}, inplace=True)
    output_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
