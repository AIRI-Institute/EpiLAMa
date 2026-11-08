import argparse
from pathlib import Path
from collections import defaultdict
import torch
from tqdm import tqdm
import pandas as pd
import ankh

from .utils import save_nested_embeddings_hdf5, correct_epitopes_df



LENGTH_LIMIT = 1024  # Ankh typically has a lower limit than ESMC


def calculate_protein_embedding(model, tokenizer, protein_sequence: str, device: torch.device):
    """Calculate embedding for a single protein sequence using Ankh."""
    # Convert the protein sequence to a list of characters
    protein_sequence = list(protein_sequence)

    outputs = tokenizer.batch_encode_plus(
        [protein_sequence],  # Wrap in a list for batch processing
        add_special_tokens=False,
        padding=False,
        is_split_into_words=True,
        return_tensors="pt"
    )

    input_ids = outputs['input_ids'].to(device)
    attention_mask = outputs['attention_mask'].to(device)

    with torch.no_grad():
        embeddings = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

    return embeddings.hidden_states[-1].squeeze(0).cpu()  # [seq_len, hidden_dim]


def extract_representations(model, tokenizer, df, device: torch.device):
    """Extract representations for all sequences in the dataframe."""
    model.eval()
    representations = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing sequences", leave=False):
            sequence = row['Protein Seq']
            full_id = row['ID']

            # Calculate embedding for the entire sequence
            embedding = calculate_protein_embedding(model, tokenizer, sequence, device)

            # Parse the ID and extract epitope region
            protein_id, epi_id, start, end, new_start, new_end = full_id.split('|')
            epitope_embedding = embedding[int(new_start):int(new_end)]

            epitope_embedding = epitope_embedding.mean(dim=0)

            representations[protein_id][epi_id][(start, end)] = epitope_embedding

    return representations


def single_run(df_path: Path, model, tokenizer, device: torch.device, embed_path: Path,
               mean: bool = True, truncate: bool = False, save_func=None):
    """Process entire dataframe in a single run."""
    df = pd.read_csv(df_path)
    embeddings_prot = {}

    if not df.empty:
        df_emb = correct_epitopes_df(df, truncate=truncate)
        embeddings_prot = extract_representations(model, tokenizer, df_emb, device)

    save_func(embeddings_prot, embed_path)


def multiple_runs(df_path: Path, model, tokenizer, device: torch.device, embed_path: Path,
                  chunksize: int = 10_000, mean: bool = True, truncate: bool = False, save_func=None):
    """Process dataframe in chunks for memory efficiency."""
    chunks = pd.read_csv(df_path, chunksize=chunksize)

    for num_chunk, chunk in enumerate(chunks):
        embeddings_prot = {}

        if not chunk.empty:
            df_emb = correct_epitopes_df(chunk, truncate=truncate)
            embeddings_prot = extract_representations(model, tokenizer, df_emb, device)

        save_func(embeddings_prot, embed_path, num_chunk)
        print(f"Processed chunk {num_chunk + 1}")


def main():
    parser = argparse.ArgumentParser(description="Extract Ankh embeddings for epitopes with context")
    parser.add_argument("-i", "--data_name", type=str, required=True, help="Path to the input CSV file")
    parser.add_argument("-m", "--model_size", type=str, choices=['base', 'large'], default='large',
                        help="Ankh model size (base/large)")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to the output HDF5 file")
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device number to use (default: 0)")
    parser.add_argument("--multiple_runs", default=False, action='store_true',
                        help="Iterative mode")
    parser.add_argument("--truncate", default=False, action='store_true',
                        help="Truncate representation")
    parser.add_argument("--chunksize", type=int, default=10000,
                        help="Chunk size for multiple runs mode (default: 10000)")
    args = parser.parse_args()

    # Define the device
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    # Load the Ankh model based on size
    print(f"Loading Ankh {args.model_size} model...")
    if args.model_size == 'large':
        model, tokenizer = ankh.load_large_model()
    else:
        model, tokenizer = ankh.load_base_model()

    model.eval()
    model.to(device)
    print(f"Model transferred to device: {device}")

    # Setup paths
    df_path = Path(args.data_name)
    embed_path = Path(args.output)
    embed_path.parent.mkdir(parents=True, exist_ok=True)

    # Run processing
    if args.multiple_runs:
        multiple_runs(df_path, model, tokenizer, device,
                      embed_path, chunksize=args.chunksize, truncate=args.truncate,
                      save_func=save_nested_embeddings_hdf5)
    else:
        single_run(df_path, model, tokenizer, device,
                   embed_path, truncate=args.truncate,
                   save_func=save_nested_embeddings_hdf5)


if __name__ == "__main__":
    main()
