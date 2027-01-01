

import pickle
import regex as re

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab.copy()
        self.merges = merges
        self.merge_rank = {pair:rank for rank, pair in enumerate(merges)}
        self.special_tokens = special_tokens or []
        self.inversed_vocab = {token:token_id for token_id,token in vocab.items()}

        # add special tokens
        next_id = max(self.vocab, default=-1) + 1
        for sp in self.special_tokens:
            token = sp.encode('utf-8')
            if token not in self.inversed_vocab:
                self.vocab[next_id] = token
                self.inversed_vocab[token] = next_id
                next_id +=1
        specials = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(sp) for sp in specials)
        self.special_pattern = re.compile(f"({pattern})") if pattern else None

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens = None):
        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)


    def encode(self, text):
        # text = "hello<|end|><|end|>world<|end|>"
        # self.special_tokens = ["<|end|>", "<|end|><|end|>"]
        IDs = []
        chunks = self.special_pattern.split(text) if self.special_pattern else [text] #['hello', '<|end|><|end|>', 'world', '<|end|>', '']
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        for chunk in chunks:
            if chunk in self.special_tokens:
                IDs.append(self.inversed_vocab[chunk.encode('utf-8')])
                continue
            words = re.findall(PAT, chunk)
            for word in words:
                bytes_list = tuple(bytes([char]) for char in word.encode('utf-8'))
                while len(bytes_list) > 1:
                    pairs = zip(bytes_list, bytes_list[1:])
                    merge = min((pair for pair in pairs if pair in self.merge_rank), key=self.merge_rank.__getitem__, default=None)
                    if merge is None:
                        break

                # for merge in self.merges:
                    new_bytes = []
                    i=0
                    while i < len(bytes_list):
                        if bytes_list[i] == merge[0] and (i+1< len(bytes_list) and bytes_list[i+1] == merge[1]):
                            new_bytes.append(bytes_list[i]+bytes_list[i+1])
                            i+=2
                        else:
                            new_bytes.append(bytes_list[i])
                            i+=1
                    bytes_list=new_bytes
                IDs.extend(self.inversed_vocab[token]for token in bytes_list)
        return IDs

    def encode_iterable(self, iterable):
        for line in iterable:
            for token_id in self.encode(line):
                yield token_id
    
    def decode(self, ids) :
        data = b"".join(self.vocab[token_id] for token_id in ids)
        return data.decode('utf-8', errors="replace")

    # my encode
    # def encode(self, text):
    #     PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    #     # special_pats = '|'.join(re.escape(sp) for sp in self.special_tokens)
    #     # chunks = re.split(special_pats, text) if special_pats else [text]
    #     IDs = []
    #     words = re.findall(PAT,text)

    #     for word in words:
    #         bytes_list = tuple(bytes([char]) for char in word.encode('utf-8'))
    #         for merge in self.merges:
    #             new_bytes = []
    #             i=0
    #             while i < len(bytes_list):
    #                 if bytes_list[i] == merge[0] and (i+1< len(bytes_list) and bytes_list[i+1] == merge[1]):
    #                     new_bytes.append(bytes_list[i]+bytes_list[i+1])
    #                     i+=2
    #                 else:
    #                     new_bytes.append(bytes_list[i])
    #                     i+=1
    #             bytes_list=new_bytes

    #         for token in bytes_list:
    #             IDs.append(self.inversed_vocab[token])
            
    #     return IDs #[1, 4, 212, ...]
