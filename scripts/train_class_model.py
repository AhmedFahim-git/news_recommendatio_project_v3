import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import PrecisionRecallDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 512

torch.device("cuda")
torch.manual_seed(1234)


class MyModel(torch.nn.Module):
    def __init__(self, num_dim: int, hidden_dim: int = 200):
        super().__init__()
        self.l1 = torch.nn.Linear(num_dim, hidden_dim)
        self.l2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.l1(x))
        return self.l2(x)


model = MyModel(1024).to("cuda")
loss_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

rl = torch.load(
    "fake_real_embed/multilingual_e5_large_real_title.pt", weights_only=True
)
fk = torch.load(
    "fake_real_embed/multilingual_e5_large_fake_title.pt", weights_only=True
)

combined = torch.concat([rl, fk])
labels = torch.concat([torch.zeros(len(rl)), torch.ones(len(fk))])

train_indices, val_indices = train_test_split(range(len(labels)), random_state=1234)


class MyDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor) -> None:
        super().__init__()
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_ds = MyDataset(combined[train_indices], labels[train_indices])
val_ds = MyDataset(combined[val_indices], labels[val_indices])

train_dl = DataLoader(train_ds, TRAIN_BATCH_SIZE, True, num_workers=4)
val_dl = DataLoader(val_ds, EVAL_BATCH_SIZE, False, num_workers=4)

val_outputs = []

for i in range(5):
    optimizer.zero_grad()
    model.train()
    for X, y in train_dl:
        output = model(X.to("cuda"))
        loss = loss_fn(output.squeeze(), y.to("cuda"))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    val_outputs = []
    with torch.no_grad():
        for X, _ in val_dl:
            val_outputs.append(model(X.to("cuda")).detach().squeeze().to("cpu"))
    auc_score = roc_auc_score(
        labels[val_indices].numpy(), torch.concat(val_outputs).numpy()
    )
    print(f"Epoch {i + 1}: Val AUC: {auc_score}")

PrecisionRecallDisplay.from_predictions(
    labels[val_indices].numpy(), torch.concat(val_outputs).numpy()
)
plt.show()
