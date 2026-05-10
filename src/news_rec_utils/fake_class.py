import os
from time import time

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 512


class MyModel(torch.nn.Module):
    def __init__(self, num_dim: int, hidden_dim: int = 200):
        super().__init__()
        self.l1 = torch.nn.Linear(num_dim, hidden_dim)
        self.l2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.l1(x))
        return self.l2(x)


class MyDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor) -> None:
        super().__init__()
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_trained_fake_model(embedding_model: str, embedding_dim: int):
    torch.device("cuda")
    torch.manual_seed(1234)

    model = MyModel(embedding_dim).to("cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    if os.environ.get("MyFlag", "0") == "1":
        rl = torch.rand((21417, embedding_dim))
        fk = torch.rand((23481, embedding_dim))
    else:
        rl = torch.load(
            f"fake_real_embed/{embedding_model}_real_title.pt", weights_only=True
        )
        fk = torch.load(
            f"fake_real_embed/{embedding_model}_fake_title.pt", weights_only=True
        )

    combined = torch.concat([rl, fk])
    labels = torch.concat([torch.zeros(len(rl)), torch.ones(len(fk))])

    train_indices, val_indices = train_test_split(range(len(labels)), random_state=1234)

    train_ds = MyDataset(combined[train_indices], labels[train_indices])
    val_ds = MyDataset(combined[val_indices], labels[val_indices])

    train_dl = DataLoader(train_ds, TRAIN_BATCH_SIZE, True, num_workers=4)
    val_dl = DataLoader(val_ds, EVAL_BATCH_SIZE, False, num_workers=4)
    time_taken = 0

    for i in range(5):
        optimizer.zero_grad()
        model.train()
        start = time()
        for X, y in train_dl:
            output = model(X.to("cuda"))
            loss = loss_fn(output.squeeze(), y.to("cuda"))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        end = time()
        time_taken += end - start
        model.eval()
        val_outputs = []
        with torch.no_grad():
            for X, _ in val_dl:
                val_outputs.append(model(X.to("cuda")).detach().squeeze().to("cpu"))
        auc_score = roc_auc_score(
            labels[val_indices].numpy(), torch.concat(val_outputs).numpy()
        )
        print(f"Epoch {i + 1}: Val AUC: {auc_score}")
    print(f"Time taken for {embedding_dim} is {time_taken}")
    return model
