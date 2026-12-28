import os
import tempfile
from itertools import tee
from pathlib import Path

import torch
import torch.nn as nn
from datasets import load_dataset

from Model import HelloTransformer
from Tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, encode_text


DATASET_NAME = "FradSer/OpenSubtitles-en-zh-cn-20m"
MODEL_MAX_LENGTH = 500
SOURCE_FIELDS = ("en", "eng", "english", "source", "src", "text_en", "english_text")
TARGET_FIELDS = (
    "zh",
    "zh-cn",
    "zh_cn",
    "zho",
    "chinese",
    "target",
    "tgt",
    "text_zh",
    "chinese_text",
)


def _find_text(values, candidates):
    normalized = {
        str(key).lower().replace("-", "_"): value
        for key, value in values.items()
    }
    for candidate in candidates:
        value = normalized.get(candidate.lower().replace("-", "_"))
        if isinstance(value, str):
            return value
    return None


def extract_translation(row):
    translation = row.get("translation")
    if isinstance(translation, dict):
        source = _find_text(translation, SOURCE_FIELDS)
        target = _find_text(translation, TARGET_FIELDS)
        if source is not None and target is not None:
            return source, target

    source = _find_text(row, SOURCE_FIELDS)
    target = _find_text(row, TARGET_FIELDS)
    if source is not None and target is not None:
        return source, target

    raise ValueError(
        "Unsupported translation row; expected English and Chinese text fields, "
        f"got keys: {sorted(row.keys())}"
    )


def make_batch(pairs, max_length, device):
    source_sequences = [
        encode_text(source)[:max_length]
        for source, _ in pairs
    ]
    target_sequences = [
        encode_text(target)[: max_length - 1]
        for _, target in pairs
    ]
    decoder_sequences = [[BOS_ID] + target for target in target_sequences]
    label_sequences = [target + [EOS_ID] for target in target_sequences]

    source_length = max(map(len, source_sequences))
    target_length = max(map(len, decoder_sequences))
    source_ids = torch.full(
        (len(pairs), source_length), PAD_ID, dtype=torch.long, device=device
    )
    decoder_ids = torch.full(
        (len(pairs), target_length), PAD_ID, dtype=torch.long, device=device
    )
    labels = torch.full_like(decoder_ids, PAD_ID)

    for index, sequence in enumerate(source_sequences):
        source_ids[index, : len(sequence)] = torch.tensor(
            sequence, dtype=torch.long, device=device
        )
    for index, (decoder_sequence, label_sequence) in enumerate(
        zip(decoder_sequences, label_sequences)
    ):
        decoder_ids[index, : len(decoder_sequence)] = torch.tensor(
            decoder_sequence, dtype=torch.long, device=device
        )
        labels[index, : len(label_sequence)] = torch.tensor(
            label_sequence, dtype=torch.long, device=device
        )

    source_mask = source_ids.eq(PAD_ID)[:, None, None, :]
    causal_mask = torch.triu(
        torch.ones(target_length, target_length, dtype=torch.bool, device=device),
        diagonal=1,
    )[None, None, :, :]
    target_padding_mask = decoder_ids.eq(PAD_ID)[:, None, None, :]
    target_mask = causal_mask | target_padding_mask
    return source_ids, decoder_ids, labels, source_mask, target_mask


def iter_batches(dataset, batch_size, max_length, device, max_samples=None):
    batch = []
    sample_count = 0
    for row in dataset:
        source, target = extract_translation(row)
        if not source or not target:
            continue
        batch.append((source, target))
        sample_count += 1
        if len(batch) == batch_size:
            yield make_batch(batch, max_length, device)
            batch = []
        if max_samples is not None and sample_count >= max_samples:
            break
    if batch:
        yield make_batch(batch, max_length, device)


def preview_first_row(dataset):
    if hasattr(dataset, "take"):
        first_row = next(iter(dataset.take(1)), None)
    else:
        iterator = iter(dataset)
        if iterator is dataset:
            preview_iterator, dataset = tee(iterator)
            first_row = next(preview_iterator, None)
        else:
            first_row = next(iterator, None)

    if first_row is None:
        raise ValueError("The training dataset is empty")

    source, target = extract_translation(first_row)
    print("First training pair:")
    print(f"English: {source}")
    print(f"Chinese: {target}")
    return dataset


def transformer_learning_rate(step_num, d_model, warmup_steps):
    return d_model ** -0.5 * min(
        step_num ** -0.5,
        step_num * warmup_steps ** -1.5,
    )


def save_checkpoint(checkpoint, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=save_path.parent,
        prefix=f".{save_path.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_path)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, save_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def train(
    model=None,
    epochs=1,
    warmup_steps=4000,
    batch_size=32,
    max_length=MODEL_MAX_LENGTH,
    max_samples=None,
    shuffle_buffer_size=10_000,
    dataset=None,
    save_path=Path(__file__).parent / "Models" / "hello_transformer.pth",
    resume_from=None,
):
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 1 <= max_length <= MODEL_MAX_LENGTH:
        raise ValueError(f"max_length must be between 1 and {MODEL_MAX_LENGTH}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")
    save_path = Path(save_path)
    resume_checkpoint = None
    checkpoint_path = Path(resume_from) if resume_from is not None else save_path
    if resume_from is not None or checkpoint_path.is_file():
        resume_checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if resume_checkpoint.get("tokenizer") != "utf-8-byte":
            raise ValueError("Checkpoint was not trained with the UTF-8 byte tokenizer")
        if resume_checkpoint.get("vocab_size") != VOCAB_SIZE:
            raise ValueError("Checkpoint vocabulary size does not match the tokenizer")
        if model is None:
            model = HelloTransformer(
                vocab_size=VOCAB_SIZE,
                d_model=resume_checkpoint["d_model"],
                num_heads=resume_checkpoint["num_heads"],
                num_layers=resume_checkpoint["num_layers"],
            )
    if model is None:
        model = HelloTransformer(vocab_size=VOCAB_SIZE, d_model=32)
    if model.embedding.num_embeddings != VOCAB_SIZE:
        raise ValueError(f"Model vocabulary size must be {VOCAB_SIZE}")

    if dataset is None:
        dataset = load_dataset(DATASET_NAME, split="train", streaming=True)

    dataset = preview_first_row(dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    device_count = torch.cuda.device_count() if device.type == "cuda" else 0
    training_model = model
    if device_count > 1:
        training_model = nn.DataParallel(model)
        print(f"Using {device_count} GPUs")
        if batch_size < device_count:
            print(
                f"Warning: batch_size ({batch_size}) is smaller than the GPU "
                f"count ({device_count}); not all GPUs can process each batch."
            )
    else:
        print(f"Using device: {device}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0)
    step_num = 0
    start_epoch = 0
    if resume_checkpoint is not None:
        required_keys = ("optimizer_state_dict", "epoch", "step_num")
        if any(key not in resume_checkpoint for key in required_keys):
            raise ValueError(
                "Checkpoint does not contain optimizer and epoch state required "
                "to resume training"
            )
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_epoch = resume_checkpoint["epoch"]
        step_num = resume_checkpoint["step_num"]
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        epoch_dataset = dataset
        if shuffle_buffer_size > 1 and hasattr(dataset, "shuffle"):
            epoch_dataset = dataset.shuffle(
                buffer_size=shuffle_buffer_size, seed=epoch
            )

        total_loss = 0.0
        batch_count = 0
        batches = iter_batches(
            epoch_dataset, batch_size, max_length, device, max_samples
        )
        for batch_count, batch in enumerate(batches, start=1):
            source_ids, decoder_ids, labels, source_mask, target_mask = batch
            optimizer.zero_grad()
            logits, _ = training_model(
                source_ids,
                decoder_ids,
                src_mask=source_mask,
                tgt_mask=target_mask,
            )
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1))
            loss.backward()
            step_num += 1
            learning_rate = transformer_learning_rate(
                step_num, model.d_model, warmup_steps
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate
            optimizer.step()
            total_loss += loss.item()

            if batch_count % 1000 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, batch {batch_count}, "
                    f"loss: {loss.item():.6f}"
                )

        if batch_count == 0:
            raise ValueError("The dataset contained no usable translation pairs")
        average_loss = total_loss / batch_count
        print(
            f"Epoch {epoch + 1}/{epochs} complete: "
            f"{batch_count} batches, average loss {average_loss:.6f}"
        )

        save_checkpoint(
            {
                "tokenizer": "utf-8-byte",
                "vocab_size": VOCAB_SIZE,
                "d_model": model.d_model,
                "num_heads": model.num_heads,
                "num_layers": len(model.encoder_layers),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "step_num": step_num,
            },
            save_path,
        )
        print(f"Saved checkpoint after epoch {epoch + 1} to {save_path}")

    return model


if __name__ == "__main__":
    train(epochs=400, batch_size=32, max_samples=100_000)
