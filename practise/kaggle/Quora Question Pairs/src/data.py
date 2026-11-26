import torch
from torch.utils.data import Dataset

class QuestionPairDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return (self.X["question1"].iloc[index], self.X["question2"].iloc[index], self.y.iloc[index])


def collate_fn(batch, *, tokenizer, max_length):
    question1 = []
    question2 = []
    labels = []

    for q1, q2, label in batch:
        question1.append(q1)
        question2.append(q2)
        labels.append(label)

    encode = tokenizer(
    text=question1,
    text_pair=question2,
    padding=True,
    truncation=True,
    max_length=max_length,
    return_tensors="pt",
    )

    encode["labels"] = torch.tensor(labels, dtype=torch.long)

    return encode
