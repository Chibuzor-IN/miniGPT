import torch 

from typing import List, Dict, Any

def load_dataset(fpath: str) -> Dict[str, Any]:
    # Input:
    # Takes in a path to a file containing
    # our full training set.
    # Output:
    # Dict containing keys
    # text: str
    # vocab: List[str]
    # char_to_token_map: Dict[str, int]
    # token_to_char_map: Dict[int, str]
    text = ''
    with open(fpath, mode='r') as source:
        text = source.read()

    vocab = sorted(list(set([char for char in text])))
    char_to_token_map = {}
    token_to_char_map = {}

    for index, char in enumerate(vocab):
        char_to_token_map[char] = index
        token_to_char_map[index] = char

    return {
        'text': text,
        'vocab': vocab,
        'char_to_token_map': char_to_token_map,
        'token_to_char_map': token_to_char_map
    }

def encode(text: str, char_to_token_map: Dict[str, int]) -> List[int]:
    return [char_to_token_map[char] for char in text]

def decode(tokens: List[int], token_to_char_map: Dict[int, str]) -> str:
    return ''.join([token_to_char_map[token] for token in tokens])

def load_data_tensor(text: str, char_to_token_map: Dict[str, int]) -> torch.Tensor:
    tokenized_text = encode(text, char_to_token_map)
    return torch.tensor(tokenized_text, dtype=torch.long)

def load_test_val_split(text: str, char_to_token_map: Dict[str, int]):
    tensor = load_data_tensor(text, char_to_token_map)
    train_perc = 0.9
    train_idx = int(len(tensor)*train_perc)
    train = tensor[:train_idx]
    val = tensor[train_idx:]

    return (train, val)

context_length = 1024
batch_size = 8

torch.manual_seed(1337)
def sample_batch(tensor):
    idxs = torch.randint(0, len(tensor)-context_length, (batch_size, ))
    xb = torch.stack([tensor[idx:idx+context_length] for idx in idxs])
    yb = torch.stack([tensor[idx+1:idx+context_length+1] for idx in idxs])

    return (xb, yb)

def get_batch(split):
    data = train if split == 'train' else val
    return sample_batch(data)


dataset = load_dataset('tinystories_20mb.txt')
text = dataset['text']
char_to_token_map = dataset['char_to_token_map']
token_to_char_map = dataset['token_to_char_map']
train, val = load_test_val_split(text, char_to_token_map)
xb, yb = sample_batch(train)
vocab_size = len(dataset['vocab'])
max_iters = 10000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embed = 384
n_heads = 6
n_layers = 6
dropout = 0.2
use_kv_cache = True