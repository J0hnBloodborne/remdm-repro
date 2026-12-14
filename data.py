"""Dataset preparation. Outputs go to <out>/data.

  python data.py owt          # OpenWebText validation blocks (Gate 1, MAUVE refs)
  python data.py tinystories  # 8k BPE tokenizer + 256-token training blocks
  python data.py inspect      # print sample blocks, BPE tokens, and q_xt masking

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


def inspect_data():
    """Print representative dataset blocks, tokenization, and forward masking."""
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    from diffusion import EPS, q_xt
    from model import MASK_ID as OWT_MASK

    d = out_dir() / "data"
    gen = torch.Generator().manual_seed(0)
    t_demo = 0.5
    move = torch.tensor([[(1 - EPS) * t_demo]])  # 1 - alpha_t

    ts_train_p = d / f"tinystories_train_{TS_LEN}.npy"
    ts_valid_p = d / f"tinystories_valid_{TS_LEN}.npy"
    ts_tok_p = d / "tinystories_bpe8k.json"
    if ts_valid_p.exists() and ts_tok_p.exists():
        ts_tr = np.load(ts_train_p, mmap_mode="r") if ts_train_p.exists() else None
        ts_va = np.load(ts_valid_p, mmap_mode="r")
        tok = Tokenizer.from_file(str(ts_tok_p))
        row = ts_va[0].astype(np.int64)
        x0 = torch.from_numpy(row)[None]  # (1, 256)
        xt = q_xt(x0, move, mask_id=1, generator=gen)
        masked_n = int((xt == 1).sum().item())

        print("=== TinyStories (8,192 BPE, L = 256, BOS/EOS = 0, [MASK] = 1) ===")
        if ts_tr is not None:
            print(f"train shape: {ts_tr.shape} ({ts_tr.size / 1e6:.1f}M tokens)")
        print(f"valid shape: {ts_va.shape} ({ts_va.size / 1e6:.1f}M tokens)")
        print(f"block[0] framing: pos[0]={row[0]} (<|endoftext|>), pos[-1]={row[-1]} (<|endoftext|>)")
        print(f"first 20 ids:    {row[:20].tolist()}")
        pieces = [tok.decode([int(i)], skip_special_tokens=False) for i in row[:20]]
        print(f"first 20 tokens: {pieces}")
        masked_view = [
            "[MASK]" if int(i) == 1 else tok.decode([int(i)], skip_special_tokens=False)
            for i in xt[0, :24].tolist()
        ]
        print(f"q_xt at t=0.5 (alpha_t={1 - float(move):.3f}): shape={tuple(xt.shape)}, masked={masked_n}/256")
        print("masked preview: ", "".join(masked_view).replace("\n", "\\n"))
        print()

    owt_p = d / "owt_valid_1024.npy"
    if owt_p.exists():
        owt = np.load(owt_p, mmap_mode="r")
        try:
            gpt2 = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        except OSError:
            gpt2 = AutoTokenizer.from_pretrained("gpt2")
        row = owt[0].astype(np.int64)
        x0 = torch.from_numpy(row)[None]  # (1, 1024)
        xt = q_xt(x0, move, mask_id=OWT_MASK, generator=gen)
        masked_n = int((xt == OWT_MASK).sum().item())

        print("=== OpenWebText Validation (GPT-2 BPE 50,257 + [MASK] = 50,257, L = 1024) ===")
        print(f"valid shape: {owt.shape} ({owt.size / 1e6:.1f}M tokens)")
        print(f"block[0] framing: pos[0]={row[0]} (EOS), pos[-1]={row[-1]} (EOS)")
        print(f"first 20 ids:    {row[:20].tolist()}")
        pieces = [gpt2.decode([int(i)]) for i in row[:20]]
        print(f"first 20 tokens: {pieces}")
        masked_view = [
            "[MASK]" if int(i) == OWT_MASK else gpt2.decode([int(i)])
            for i in xt[0, :24].tolist()
        ]
        print(f"q_xt at t=0.5 (alpha_t={1 - float(move):.3f}): shape={tuple(xt.shape)}, masked={masked_n}/1024")
        print("masked preview: ", "".join(masked_view).replace("\n", "\\n"))


if __name__ == "__main__":
    {"owt": prepare_owt, "tinystories": prepare_tinystories, "inspect": inspect_data}[sys.argv[1]]()
