import regex as re

def bpe(input_path, vocab_size, special_tokens):
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    # 1) Init the vocabulary
    vocab = {int(i):bytes([i]) for i in range(256)}
    cur_vocab_size = 256
    for special_token in special_tokens:
        vocab[cur_vocab_size] = special_token.encode('utf-8')
        cur_vocab_size +=1
    merge = []

    # 2) Pre-Tokenization
    with open(input_path,'r', encoding='utf-8') as f:
        text = f.read()
    special_pats = '|'.join(re.escape(sp) for sp in special_tokens)
    chunks = re.split(special_pats, text) if special_pats else [text]
    
    word_frequency = {}
    for chunk in chunks:
        for match in re.finditer(PAT, chunk):
            word = match.group()
            key = tuple(bytes([i]) for i in word.encode('utf-8')) # 'abc' -> (b'a', b'b', b'c')
            word_frequency[key] = word_frequency.get(key, 0) + 1 


    while cur_vocab_size < vocab_size:
        # 3) Pair and Calculate
        pair_frequency = {}
        for word,freq in word_frequency.items():
            for i in range(0,len(word)-1):
                paired = (word[i], word[i+1])
                pair_frequency[paired] = pair_frequency.get(paired,0) + freq

        # 4) choose the most frequent and merge
        if len(pair_frequency) > 0:
            merged_pair = max(pair_frequency, key=(lambda k:(pair_frequency[k], k))) # ('a', 'b')
            merge.append(merged_pair) #[('a','b')]
            vocab[cur_vocab_size] = merged_pair[0] + merged_pair[1]
            cur_vocab_size +=1
        else:
            break

        # 5) adjust the word_frequency
        new_word_frequency= {}
        for word,freq in word_frequency.items():
            new_word = []
            idx = 0
            while idx < len(word):
                if (word[idx] == merged_pair[0]) and ( idx+1<len(word) and word[idx+1]== merged_pair[1]):
                    new_word.append(word[idx]+word[idx+1])
                    idx +=2
                else:
                    new_word.append(word[idx])
                    idx +=1
            new_word_frequency[tuple(new_word)] = new_word_frequency.get(tuple(new_word),0) + freq
        word_frequency = new_word_frequency

                        
    return vocab, merge
