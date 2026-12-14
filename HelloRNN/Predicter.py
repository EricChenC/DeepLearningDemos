import argparse
from pathlib import Path

import torch

if __package__:
    from .Model import CharRNN
else:
    from Model import CharRNN


TEXT = "Tim buy a apple, Cook buy a banana"
CHARS = sorted(set(TEXT))
CHAR_TO_IDX = {char: index for index, char in enumerate(CHARS)}
IDX_TO_CHAR = {index: char for char, index in CHAR_TO_IDX.items()}
HIDDEN_SIZE = 32
DEFAULT_CHECKPOINT = Path(__file__).parent / "Models" / "char_rnn.pth"


def predict(start_text="h", length=20, checkpoint_path=DEFAULT_CHECKPOINT):
    if not start_text:
        raise ValueError("start_text must contain at least one character")
    if length < 0:
        raise ValueError("length must be non-negative")

    unknown_chars = sorted(set(start_text) - set(CHAR_TO_IDX))
    if unknown_chars:
        raise ValueError(
            f"start_text contains characters outside the vocabulary: {unknown_chars}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharRNN(vocab_size=len(CHARS), hidden_size=HIDDEN_SIZE).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    generated = list(start_text)
    input_ids = torch.tensor(
        [[CHAR_TO_IDX[char] for char in start_text]],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        logits, hidden = model(input_ids)
        for index in range(length):
            next_idx = logits[0, -1].argmax().item()
            generated.append(IDX_TO_CHAR[next_idx])
            if index + 1 < length:
                next_token = torch.tensor([[next_idx]], dtype=torch.long, device=device)
                logits, hidden = model(next_token, hidden)

    return "".join(generated)


def main():
    parser = argparse.ArgumentParser(description="Predict text with the trained CharRNN.")
    parser.add_argument("--start", default="Cook buy", help="Starting text from the vocabulary")
    parser.add_argument("--length", type=int, default=20, help="Number of characters to generate")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the saved CharRNN state_dict",
    )
    args = parser.parse_args()

    # print args start
    print(f"Starting text: {args.start}")

    print(predict(args.start, args.length, args.checkpoint))


if __name__ == "__main__":
    main()