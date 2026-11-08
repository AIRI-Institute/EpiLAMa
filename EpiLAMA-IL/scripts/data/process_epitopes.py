import argparse
from pathlib import Path
import pandas as pd

from .utils import filter_mhc_class, filter_by_length, remove_ambiguous_epitopes, \
                   filter_cytokine_class, filter_host


def process_tcell_data(input_path, human, cytokine_class):
    tcell_data = pd.read_csv(input_path)
    filtered_data  = filter_mhc_class(tcell_data, column_name='MHC Class', mhc_class='II')
    filtered_data  = filter_by_length(filtered_data, column_name='Epitope Seq', min_length=13, max_length=25)
    if human == True:
        filtered_data = filter_host(filtered_data, host_column='Host', host='Homo sapiens (human)')

    filtered_data = filter_cytokine_class(filtered_data, column_name='Response measured', 
        cytokine_class=cytokine_class)

    # Filter rows based on unique labels per epitope and response measured
    filtered_data = remove_ambiguous_epitopes(filtered_data)

    filtered_data.drop(columns=['Evidence Code', 'Antigen Source', 'MHC Class', 'MHC Allele'],
         inplace=True)
    filtered_data = filtered_data.drop_duplicates()
    return filtered_data


def main():
    parser = argparse.ArgumentParser(description="Process raw epitope CSV into filtered dataset")
    parser.add_argument("--input", "-i", required=False, default="data/external/tcell_full_v3_processed_extended.csv",
                        help="Path to raw epitope CSV")
    parser.add_argument("--human", required=False, default=False, action='store_true',
                        help="Flag to filter epitopes tested in human")
    parser.add_argument("--cytokine-class", required=True, 
                        choices=['IFNg release', 'IL-2 release', 'IL-4 release', 'IL-10 release'],
                        help="Flag to filter epitopes tested in human")
    parser.add_argument("--output", "-o", required=False, default="data/processed/filtered_epitopes.csv",
                        help="Path to write processed CSV")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    filtered_tcell_data = process_tcell_data(input_path=input_path,
                                             human=args.human,
                                             cytokine_class=args.cytokine_class,
                                             )
    filtered_tcell_data.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
