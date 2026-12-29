from pathlib import Path

import torch

from Model import HelloTransformer
from Tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, decode_tokens, encode_text


def predict(
    start_text,
    max_new_tokens=128,
    checkpoint_path=Path(__file__).parent / "Models" / "hello_transformer.pth",
):
    if not start_text:
        raise ValueError("start_text must contain at least one character")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("tokenizer") != "utf-8-byte":
        raise ValueError("Checkpoint was not trained with the UTF-8 byte tokenizer")
    if checkpoint.get("vocab_size") != VOCAB_SIZE:
        raise ValueError("Checkpoint vocabulary size does not match the tokenizer")

    model = HelloTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=checkpoint["d_model"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    source_tokens = encode_text(start_text)
    if len(source_tokens) > model.positional_encoding.size(1):
        raise ValueError("Source text is longer than the model's positional encoding")
    if max_new_tokens > model.positional_encoding.size(1) - 1:
        raise ValueError("max_new_tokens exceeds the model's positional encoding limit")
    source = torch.tensor([source_tokens], dtype=torch.long, device=device)
    generated = [BOS_ID]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            decoder_input = torch.tensor(
                [generated], dtype=torch.long, device=device
            )
            logits, _ = model(source, decoder_input)
            next_logits = logits[0, -1].clone()
            next_logits[PAD_ID] = float("-inf")
            next_logits[BOS_ID] = float("-inf")
            next_token = next_logits.argmax().item()
            if next_token == EOS_ID:
                break
            generated.append(next_token)

    return decode_tokens(generated[1:])


def main():
    start_text = input("Enter starting text (English): ")
    # max_new_tokens = int(input("Enter maximum output token count: "))
    #default max_new_tokens to 128 if not provided
    max_new_tokens = 128
    print(predict(start_text=start_text, max_new_tokens=max_new_tokens))


if __name__ == "__main__":
    main()
