"""Dataset preparation. Outputs go to <out>/data.

  python data.py owt          # OpenWebText validation blocks (Gate 1, MAUVE refs)
  python data.py tinystories  # 8k BPE tokenizer + 256-token training blocks

OpenWebText validation follows the official dataloader: the last 100,000
documents of the train split, GPT-2 tokens with EOS after each document,
concatenated per map batch of 1,000 documents (remainder dropped), cut into
1,022-token pieces with BOS and EOS added (1,024 tokens).
"""
import sys

import numpy as np

from sample import out_dir

OWT_VALID_DOCS = 100_000
MAP_BATCH = 1000  # datasets.map default batch size, as in the official code
TS_VOCAB = 8192
TS_LEN = 256


def wrap_blocks(token_lists, block, bos, eos):
    """Official _group_texts on one map batch."""
    flat = [t for toks in token_lists for t in toks + [eos]]
    n = block - 2
    total = (len(flat) // n) * n
    return [[bos] + flat[i: i + n] + [eos] for i in range(0, total, n)]


def prepare_owt():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    path = hf_hub_download("Skylion007/openwebtext", "plain_text/train-00079-of-00080.parquet",
                           repo_type="dataset")
    texts = pq.read_table(path).column("text").to_pylist()[-OWT_VALID_DOCS:]
    tok = AutoTokenizer.from_pretrained("gpt2")
    eos = tok.eos_token_id  # GPT-2: BOS = EOS = 50256
    blocks = []
    for i in range(0, len(texts), MAP_BATCH):
        ids = tok(texts[i: i + MAP_BATCH], add_special_tokens=False)["input_ids"]
        blocks += wrap_blocks(ids, 1024, eos, eos)
    arr = np.asarray(blocks, dtype=np.uint16)
    dst = out_dir() / "data" / "owt_valid_1024.npy"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, arr)
    print(dst, arr.shape)


def prepare_tinystories():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    d = out_dir() / "data"
    d.mkdir(parents=True, exist_ok=True)
    files = {s: hf_hub_download("roneneldan/TinyStories", f"TinyStoriesV2-GPT4-{s}.txt",
                                repo_type="dataset") for s in ("train", "valid")}

    def stories(path):
        with open(path, encoding="utf8") as f:
            return [s.strip() for s in f.read().split("<|endoftext|>") if s.strip()]

    train, valid = stories(files["train"]), stories(files["valid"])
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    # ids: 0 = <|endoftext|> (BOS/EOS), 1 = [MASK]
    trainer = trainers.BpeTrainer(vocab_size=TS_VOCAB, special_tokens=["<|endoftext|>", "[MASK]"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(train, trainer=trainer)
    tok.save(str(d / "tinystories_bpe8k.json"))

    for split, docs in (("train", train), ("valid", valid)):
        blocks = []
        for i in range(0, len(docs), MAP_BATCH):
            ids = [e.ids for e in tok.encode_batch(docs[i: i + MAP_BATCH])]
            blocks += wrap_blocks(ids, TS_LEN, 0, 0)
        arr = np.asarray(blocks, dtype=np.uint16)
        np.save(d / f"tinystories_{split}_{TS_LEN}.npy", arr)
        print(split, arr.shape, f"{arr.size / 1e6:.0f}M tokens")


if __name__ == "__main__":
    {"owt": prepare_owt, "tinystories": prepare_tinystories}[sys.argv[1]]()
