import os
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset


def get_tokenizer() -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class PackedStreamingDataset(IterableDataset):
    def __init__(self, iterable, seq_len, eos_id, rank=0, world_size=1, max_blocks=None):
        self.iterable = iterable
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.rank = rank
        self.world_size = world_size
        self.max_blocks = max_blocks

    def set_shard(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        buffer = []
        block_idx = 0
        for example in self.iterable:
            buffer.extend(example["input_ids"])
            buffer.append(self.eos_id)
            while len(buffer) >= self.seq_len:
                block = buffer[: self.seq_len]
                del buffer[: self.seq_len]
                if block_idx % self.world_size == self.rank:
                    yield {"input_ids": block}
                block_idx += 1
                if self.max_blocks and block_idx >= self.max_blocks:
                    return


def download_dataset(
    down_dir: Path, target_folder: str, cache_folder: str, repo_id: str
) -> Path:
    target_dir = down_dir / target_folder
    cache_dir = down_dir / cache_folder

    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    existing = list(target_dir.rglob("*.parquet"))
    if existing:
        print(f"Dataset already present at {target_dir} ({len(existing)} parquet files)")
        return target_dir

    print(f"Checking for dataset {repo_id}...")

    snapshot_download(
        repo_id,
        repo_type="dataset",
        cache_dir=str(cache_dir),
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    return target_dir


def create_datasets(
    tokenizer: AutoTokenizer,
    data_path: str,
    seq_len: int = 512,
    hf_dataset_name: str = "Marcus2112/minipile_density-proportioned_pico",
    streaming: bool = False,
    val_docs: int = 500,
):
    if streaming:
        raw = load_dataset(hf_dataset_name, split="train", streaming=True)
        columns = raw.column_names

        def tokenize_stream(example):
            return tokenizer(
                example["text"],
                truncation=True,
                max_length=seq_len,
            )

        train_tok = raw.skip(val_docs).map(
            tokenize_stream, batched=True, remove_columns=columns
        )
        val_tok = raw.take(val_docs).map(
            tokenize_stream, batched=True, remove_columns=columns
        )
        eos_id = tokenizer.eos_token_id
        return (
            PackedStreamingDataset(train_tok, seq_len, eos_id),
            PackedStreamingDataset(val_tok, seq_len, eos_id),
        )

    down_dir = Path(data_path).parent
    target_folder = Path(data_path).name
    cache_folder = f"{target_folder}_Cache"

    dataset_dir = download_dataset(
        down_dir=down_dir,
        target_folder=target_folder,
        cache_folder=cache_folder,
        repo_id=hf_dataset_name,
    )

    dataset_format = "parquet"
    train_dataset = load_dataset(
        "parquet",
        data_files={
            "train": str(dataset_dir / "data" / f"train-*.{dataset_format}"),
        },
        cache_dir=str(dataset_dir.parent / cache_folder),
        split="train",
    )

    val_dataset = load_dataset(
        "parquet",
        data_files={
            "validation": str(dataset_dir / "data" / f"validation-*.{dataset_format}"),
        },
        cache_dir=str(dataset_dir.parent / cache_folder),
        split="validation",
    )

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=seq_len,
            return_special_tokens_mask=True,
        )

    train_dataset = train_dataset.map(
        tokenize, batched=True, remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        tokenize, batched=True, remove_columns=val_dataset.column_names
    )

    eos_id = tokenizer.eos_token_id

    def pack(examples):
        flat = []
        for ids in examples["input_ids"]:
            flat.extend(ids)
            flat.append(eos_id)
        n_blocks = len(flat) // seq_len
        return {
            "input_ids": [
                flat[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)
            ]
        }

    train_dataset = train_dataset.map(
        pack,
        batched=True,
        batch_size=1000,
        remove_columns=train_dataset.column_names,
        desc="Packing train documents",
    )
    val_dataset = val_dataset.map(
        pack,
        batched=True,
        batch_size=1000,
        remove_columns=val_dataset.column_names,
        desc="Packing validation documents",
    )

    return train_dataset, val_dataset


def create_dataloader(
    dataset,
    tokenizer: AutoTokenizer,
    batch_size: int = 8,
    shuffle: bool = True,
    num_replicas: int = 1,
    rank: int = 0,
) -> DataLoader:
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )

    if isinstance(dataset, IterableDataset):
        dataset.set_shard(rank, num_replicas)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=True,
            collate_fn=collator,
        )

    sampler = DistributedSampler(
        dataset,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=shuffle,
        drop_last=True,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collator,
    )
