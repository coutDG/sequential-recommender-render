# src/models/sasrec.py
# Run in CMD from C:\Sequential Recommender:
# "C:\Users\gdeep\anaconda3\envs\book-recommender-system\python.exe" -m src.models.sasrec

import torch
from torch import nn


class SASRec(nn.Module):
    """Encode a right-padded product history into a session vector."""

    def __init__(
        self,
        num_products: int,
        max_length: int = 10,
        embedding_dim: int = 64,
        num_heads: int = 2,
        num_blocks: int = 2,
        feedforward_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_length = max_length
        self.item_embedding = nn.Embedding(
            num_products + 1, embedding_dim, padding_idx=0
        )
        self.position_embedding = nn.Embedding(max_length, embedding_dim)
        self.input_dropout = nn.Dropout(dropout)

        # Create each block separately so its weights are independently initialized.
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=feedforward_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_blocks)
        )
        self.final_norm = nn.LayerNorm(embedding_dim)

        # True above the diagonal blocks attention to future positions.
        self.register_buffer(
            "causal_mask",
            torch.ones(max_length, max_length, dtype=torch.bool).triu(1),
            persistent=False,
        )

        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def encode_positions(self, sequences):
        # Input: [batch, time]. Each row has at least one valid product.
        time = sequences.size(1)
        positions = torch.arange(time, device=sequences.device)
        padding_mask = sequences.eq(0)

        hidden = self.item_embedding(sequences) + self.position_embedding(positions)
        hidden = self.input_dropout(hidden)

        for block in self.blocks:
            hidden = block(
                hidden,
                src_mask=self.causal_mask[:time, :time],
                src_key_padding_mask=padding_mask,
            )

        return self.final_norm(hidden)  # [batch, time, embedding_dim]

    def forward(self, sequences):
        hidden = self.encode_positions(sequences)
        last_valid = sequences.ne(0).sum(dim=1) - 1
        rows = torch.arange(sequences.size(0), device=sequences.device)
        return hidden[rows, last_valid]  # [batch, embedding_dim]

    def score_candidates(self, session_vectors, candidate_ids):
        # candidate_ids: [batch, candidates]. Reuse the input embedding table
        # for dot-product scores during sampled next-item training.
        candidates = self.item_embedding(candidate_ids)
        return (session_vectors.unsqueeze(1) * candidates).sum(dim=-1)


if __name__ == "__main__":
    # A small catalogue is enough to verify the architecture before training.
    torch.manual_seed(42)
    model = SASRec(num_products=100).eval()

    sequences = torch.tensor([
        [11, 22, 33, 0, 0, 0, 0, 0, 0, 0],
        [11, 22, 44, 0, 0, 0, 0, 0, 0, 0],
    ])
    candidate_ids = torch.tensor([[5, 12, 78], [5, 12, 78]])

    with torch.no_grad():
        hidden = model.encode_positions(sequences)
        sessions = model(sequences)
        scores = model.score_candidates(sessions, candidate_ids)

        # Changing the third item must leave the first two positions unchanged.
        torch.testing.assert_close(hidden[0, :2], hidden[1, :2])

        # Appending padding must leave the final valid session vector unchanged.
        torch.testing.assert_close(sessions, model(sequences[:, :3]))

        # Both examples have three valid items, so position 2 represents intent.
        torch.testing.assert_close(sessions, hidden[:, 2])
        assert scores.shape == (2, 3)
        assert torch.isfinite(scores).all()

    print("Session vector shape:", tuple(sessions.shape))
    print("Candidate score shape:", tuple(scores.shape))
    print("Causal attention, right padding, and final-position checks passed.")
