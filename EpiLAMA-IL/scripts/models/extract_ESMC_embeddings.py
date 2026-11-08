import argparse
from pathlib import Path
from collections import defaultdict
import torch
from tqdm import tqdm
import pandas as pd

from .utils import save_nested_embeddings_hdf5, correct_epitopes_df
from esm.models.esmc import ESMC


LENGTH_LIMIT = 2048


class DataLoader:
    """
    Data loader for reading a FASTA file and creating batches based on a token limit.

    Args:
    - df (pd.DataFrame): Dataframe with sequences and IDs.
    - model (object): Model object with a `_tokenize` method for tokenizing sequences.
    - batch_token_limit (int, optional): Maximum number of tokens per batch.
    """
    def __init__(self, df, model, batch_token_limit=LENGTH_LIMIT + 2):
        self.df = df
        self.batch_token_limit = batch_token_limit
        self.model = model
        self.sequences = df['Protein Seq']
        self.id = df['ID']
        self.total_sequences = len(self.df)

    def __len__(self):
        # Approximate total number of batches
        total_tokens = sum(len(seq) + 2 for seq in self.sequences)  # +2 for BOS and EOS tokens
        return (total_tokens + self.batch_token_limit - 1) // self.batch_token_limit

    def __iter__(self):
        ids, lengths, seqs = [], [], []
        current_token_count = 0

        for i, seq in enumerate(self.sequences):
            seq_length = len(seq)
            token_count = seq_length + 2  # Include BOS and EOS tokens
            if current_token_count + token_count > self.batch_token_limit and ids:
                # Yield current batch if adding the new sequence exceeds the token limit
                tokens = self.model._tokenize(seqs)
                yield ids, lengths, tokens
                ids, lengths, seqs = [], [], []
                current_token_count = 0

            # Add the current sequence to the batch
            ids.append(self.id.iloc[i])
            lengths.append(seq_length)
            seqs.append(seq)
            current_token_count += token_count

        # Yield any remaining sequences
        if ids:
            tokens = self.model._tokenize(seqs)
            yield ids, lengths, tokens


def extract_representations(model, df):
    model.eval()
    representations = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    data_loader = DataLoader(df, model=model)

    with torch.no_grad():
        for batch_ids, batch_lengths, batch_tokens in tqdm(data_loader, desc="Processing batches", leave=False):
            output = model(batch_tokens)
            embeddings = output.embeddings.detach().cpu()  # (batch_size, seq_len, hidden_size)

            for i, full_id in enumerate(batch_ids):
                embedding = embeddings[i, 1:batch_lengths[i]+1, :]  # seq_len, hidden_size

                db_id, epi_id, start, end, new_start, new_end = full_id.split('|')
                embedding = embedding[int(new_start):int(new_end)]
                
                embedding = embedding.mean(dim=0)
                representations[db_id][epi_id][(start, end)] = embedding

    return representations


def single_run(df_path, model, truncate, embed_path: Path, 
    save_func=save_nested_embeddings_hdf5):
    df = pd.read_csv(df_path)
    embeddings_prot = {}

    if not df.empty:
        df_emb = correct_epitopes_df(df, truncate=truncate)
        embeddings_prot = extract_representations(model, df_emb)

    save_func(embeddings_prot, embed_path)


def multiple_runs(df_path, model, embed_path, 
                  truncate,
                  chunksize: int = 25_000, 
                  save_func=save_nested_embeddings_hdf5):
    
    chunks = pd.read_csv(df_path, chunksize=chunksize)

    for num_chunk, chunk in enumerate(chunks):
        embeddings_prot = {}

        if not chunk.empty:
            df_emb = correct_epitopes_df(chunk, truncate=truncate)
            embeddings_prot = extract_representations(model, df_emb)

        save_func(embeddings_prot, embed_path, num_chunk)
        print(f"Processed chunk {num_chunk + 1}")


def main():
    parser = argparse.ArgumentParser(description="Extracting ESMC representations")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to the input CSV file")
    parser.add_argument("-m", "--model-checkpoint", type=str, required=True, help="Model checkpoint identifier")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to the output HDF5 file")
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device number to use (default: 0)")
    parser.add_argument("--multiple-runs", default=False, action='store_true',
                        help="Iterative mode")
    parser.add_argument("--truncate", default=False, action='store_true',
                        help="Truncate representation")
    parser.add_argument("--chunksize", type=int, default=10000,
                        help="Chunk size for multiple runs mode (default: 10000)")
    args = parser.parse_args()

    # Define the device
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    # Load the model based on the checkpoint identifier
    if args.model_checkpoint == 'esmc-300m':
        model = ESMC.from_pretrained("esmc_300m").to(device)  # "cuda" or "cpu"
        print("Model transferred to device:", model.device)

    elif args.model_checkpoint == 'esmc-600m':
        model = ESMC.from_pretrained("esmc_600m").to(device)
        print("Model transferred to device:", model.device)
    else:
        print("Model not found!") 
        print("Choose a valid model checkpoint: 'esmc-300m' or 'esmc-600m'")
        exit(1)


    if args.multiple_runs:
        multiple_runs(df_path=args.input, 
            model=model, 
            embed_path=args.output,
            chunksize=25_000,
            truncate=args.truncate)
    else:
        single_run(df_path=args.input,
                   model=model, 
                   embed_path=args.output, 
                   truncate=args.truncate)


if __name__ == "__main__":
    main()
