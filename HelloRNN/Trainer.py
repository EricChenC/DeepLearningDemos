
from pathlib import Path

import torch
import torch.nn as nn
from Model import CharRNN

TEXT = "Tim buy a apple, Cook buy a banana"

chars = sorted(set(TEXT))
char_to_idx = {char: index for index, char in enumerate(chars)}
idx_to_char = {index: char for char, index in enumerate(char_to_idx)}


def train(
    model,
    epochs=1000,
    lr=0.001,
    save_path=Path(__file__).with_name("char_rnn.pth"),
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    input_seq = torch.tensor(
        [[char_to_idx[char] for char in TEXT[:-1]]],
        dtype=torch.long,
        device=device,
    )
    target_seq = torch.tensor(
        [[char_to_idx[char] for char in TEXT[1:]]],
        dtype=torch.long,
        device=device,
    )

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(input_seq)
        loss = criterion(logits.reshape(-1, len(chars)), target_seq.reshape(-1))
        loss.backward()
        optimizer.step()

        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.6f}")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Saved trained model to {save_path}")
    return model


if __name__ == "__main__":
    model = CharRNN(vocab_size=len(chars), hidden_size=32)
    train(
        model,
        epochs=1000,
        lr=0.001,
        save_path=Path(__file__).parent / "Models" / "char_rnn.pth",
    )


