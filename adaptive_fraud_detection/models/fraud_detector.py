import torch
import torch.nn.functional as F
from utils.graph_builder import build_graph_data
from utils.metrics import classification_report
from models.gnn_model import FraudGNN


class FraudDetector:
    def __init__(self, transaction_path: str, device: str = None):
        self.transaction_path = transaction_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.data = None
        self.model = None

    def load_data(self):
        import pandas as pd

        return pd.read_csv(self.transaction_path)

    def prepare_data(self, train_ratio: float = 0.8):
        df = self.load_data()
        data = build_graph_data(df)
        self.data = data.to(self.device)
        self.model = FraudGNN(
            in_channels=self.data.x.size(1),
            hidden_channels=64,
            edge_attr_dim=self.data.edge_attr.size(1),
        ).to(self.device)
        num_edges = self.data.edge_index.size(1)
        indices = torch.randperm(num_edges, device=self.device)
        train_size = int(num_edges * train_ratio)
        return self.data, indices[:train_size], indices[train_size:]

    def train(self, epochs: int = 20, lr: float = 0.001):
        data, train_idx, test_idx = self.prepare_data()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        history = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            optimizer.zero_grad()
            logits = self.model(data.x, data.edge_index, data.edge_attr)
            loss = F.binary_cross_entropy_with_logits(
                logits[train_idx], data.y[train_idx].float()
            )
            loss.backward()
            optimizer.step()

            self.model.eval()
            with torch.no_grad():
                train_probs = torch.sigmoid(logits[train_idx])
                train_preds = (train_probs > 0.5).long()
                train_report = classification_report(
                    train_preds.cpu().numpy(), data.y[train_idx].cpu().numpy()
                )
                validation_logits = self.model(data.x, data.edge_index, data.edge_attr)
                valid_probs = torch.sigmoid(validation_logits[test_idx])
                valid_preds = (valid_probs > 0.5).long()
                valid_report = classification_report(
                    valid_preds.cpu().numpy(), data.y[test_idx].cpu().numpy()
                )

            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.item()),
                    "train_accuracy": train_report["accuracy"],
                    "validation_accuracy": valid_report["accuracy"],
                    "precision": valid_report["precision"],
                    "recall": valid_report["recall"],
                    "f1": valid_report["f1"],
                }
            )

        return history

    def evaluate(self):
        data, train_idx, test_idx = self.prepare_data()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(data.x, data.edge_index, data.edge_attr)
            probs = torch.sigmoid(logits[test_idx])
            preds = (probs > 0.5).long()
        return classification_report(preds.cpu().numpy(), data.y[test_idx].cpu().numpy())
