import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocess import MAPPING_PATH


class SessionDataset(Dataset):
    """One example per session: predict the next item from the recent history."""

    def __init__(self, path, max_length=10):
        if max_length < 1:
            raise ValueError("max_length must be positive")

        table = pq.read_table(path, columns=["history", "target"])
        histories = table.column("history").combine_chunks()

        # Store variable-length histories in one flat array. Consecutive offsets
        # give the start and end of each session without a Python list per row.
        self.offsets = histories.offsets.to_numpy()
        self.items = histories.values.to_numpy()
        self.targets = table.column("target").combine_chunks().to_numpy()
        self.max_length = max_length

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        recent = self.items[max(start, end - self.max_length):end]

        # Right padding preserves order. The encoder will read the final valid
        # position at length - 1. Product ID 0 is reserved for padding.
        sequence = torch.zeros(self.max_length, dtype=torch.long)
        length = len(recent)
        sequence[:length] = torch.tensor(recent, dtype=torch.long)

        return sequence, length, int(self.targets[index])


if __name__ == "__main__":
    dataset = SessionDataset(MAPPING_PATH.parent / "uk_train.parquet")
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    sequences, lengths, targets = next(iter(loader))

    valid_positions = torch.arange(dataset.max_length)[None, :] < lengths[:, None]
    assert torch.all(lengths >= 1)
    assert torch.all(lengths <= dataset.max_length)
    assert torch.all(sequences[valid_positions] > 0)
    assert torch.all(sequences[~valid_positions] == 0)
    assert torch.all(targets > 0)

    print(f"Training examples: {len(dataset):,}")
    print(f"Sequence batch shape: {tuple(sequences.shape)}")  # (128, 10)
    print(f"Length batch shape: {tuple(lengths.shape)}")      # (128,)
    print(f"Target batch shape: {tuple(targets.shape)}")      # (128,)
    print("First padded history:", sequences[0].tolist())
    print("First valid length:", lengths[0].item())
    print("First next-item target:", targets[0].item())
