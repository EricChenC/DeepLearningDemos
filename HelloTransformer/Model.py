import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x):
        return self.net(x)


class ProjectedAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        def split_heads(x, projection):
            x = projection(x)
            x = x.view(batch_size, -1, self.num_heads, self.depth)
            return x.permute(0, 2, 1, 3)

        q_heads = split_heads(q, self.wq)
        k_heads = split_heads(k, self.wk)
        v_heads = split_heads(v, self.wv)
        logits = torch.matmul(q_heads, k_heads.transpose(-2, -1)) / (
            self.depth ** 0.5
        )
        if mask is not None:
            logits = logits.masked_fill(mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        output = torch.matmul(weights, v_heads)
        output = output.permute(0, 2, 1, 3).contiguous()
        output = output.view(batch_size, -1, self.num_heads * self.depth)
        return self.wo(output)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attention = ProjectedAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.self_attention(x, x, x, mask))
        x = self.norm2(x + self.feed_forward(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.masked_attention = ProjectedAttention(d_model, num_heads)
        self.cross_attention = ProjectedAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        x = self.norm1(x + self.masked_attention(x, x, x, tgt_mask))
        x = self.norm2(
            x + self.cross_attention(x, enc_output, enc_output, src_mask)
        )
        x = self.norm3(x + self.feed_forward(x))
        return x


class HelloTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, num_heads=8, num_layers=6):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer(
            "positional_encoding",
            self.create_positional_encoding(seq_len=500, d_model=d_model),
        )
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads) for _ in range(num_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads) for _ in range(num_layers)]
        )
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt=None, src_mask=None, tgt_mask=None):
        if tgt is None:
            tgt = src

        enc_output = self.encoder(src, src_mask)
        logits = self.decoder(tgt, enc_output, tgt_mask, src_mask)
        return logits, enc_output

    def encoder(self, x, mask=None):
        x = self._embed_tokens(x)
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return x

    def decoder(self, x, enc_output, tgt_mask=None, src_mask=None):
        x = self._embed_tokens(x)
        if tgt_mask is None:
            length = x.size(1)
            tgt_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=x.device),
                diagonal=1,
            ).unsqueeze(0).unsqueeze(0)
        for layer in self.decoder_layers:
            x = layer(x, enc_output, tgt_mask, src_mask)
        return self.fc(x)

    def _embed_tokens(self, tokens):
        if tokens.size(1) > self.positional_encoding.size(1):
            raise ValueError("Sequence is longer than the positional encoding")
        embeddings = self.embedding(tokens) * (self.d_model ** 0.5)
        return embeddings + self.positional_encoding[:, :tokens.size(1)]

    @staticmethod
    def create_positional_encoding(seq_len, d_model):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, mask=None):
        logits = torch.matmul(q, k.transpose(-2, -1)) / (
            k.size(-1) ** 0.5
        )
        if mask is not None:
            logits = logits.masked_fill(mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        return torch.matmul(weights, v), weights

    def multi_head_attention(self, q, k, v, mask=None):
        batch_size = q.size(0)
        depth = self.d_model // self.num_heads

        def split_heads(x):
            x = x.view(batch_size, -1, self.num_heads, depth)
            return x.permute(0, 2, 1, 3)

        q_heads = split_heads(q)
        k_heads = split_heads(k)
        v_heads = split_heads(v)
        scaled_attention, _ = self.scaled_dot_product_attention(
            q_heads, k_heads, v_heads, mask
        )
        scaled_attention = scaled_attention.permute(0, 2, 1, 3).contiguous()
        return scaled_attention.view(batch_size, -1, self.d_model)
