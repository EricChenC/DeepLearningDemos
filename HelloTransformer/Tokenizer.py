PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
VOCAB_SIZE = 259


def encode_text(text):
    return list(text.encode("utf-8"))


def decode_tokens(tokens):
    return bytes(tokens).decode("utf-8", errors="replace")
