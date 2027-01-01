import argparse
from cs336_basics.faster_parallel_bpe import bpe
import pickle
import os
import time
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_path',type=str)
    parser.add_argument('--output_dir',type=str)
    parser.add_argument('--vocab_size',type=int)
    cfg = parser.parse_args()
    start = time.time()
    vocab, merge = bpe(cfg.input_path, cfg.vocab_size, special_tokens=['<|endoftext|>'] )
    elapsed = time.time() - start
    print(f'Training takes {elapsed:.3f} seconds')

    longest_token = max(vocab.values(), key=len)
    print("Longest token:", longest_token)
    print("Decoded:", longest_token.decode('utf-8', errors='replace'))
    print("Length (bytes):", len(longest_token))

    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(f'{cfg.output_dir}/vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)
    with open(f'{cfg.output_dir}/merge.pkl', 'wb') as f:
        pickle.dump(merge, f)

if __name__ == '__main__':
    main()