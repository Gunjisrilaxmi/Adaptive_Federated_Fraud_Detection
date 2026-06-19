import random
import torch
from models.gnn_model import FraudGNN
from utils.graph_builder import build_graph_data
from utils.metrics import classification_report


class BankClient:
    """Represents a federated learning client (individual bank)."""

    def __init__(self, name: str, data_df, device: str = None):
        self.name = name
        self.data_df = data_df
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.graph_data = None
        self.local_model = None
        self.train_idx = None
        self.test_idx = None
        self.local_metrics = {}
        self.num_samples = len(data_df)

    def prepare_data(self):
        """Build graph from bank's transaction data."""
        self.graph_data = build_graph_data(self.data_df).to(self.device)
        num_edges = self.graph_data.edge_index.size(1)
        indices = torch.randperm(num_edges, device=self.device)
        self.train_idx = indices[: int(num_edges * 0.8)]
        self.test_idx = indices[int(num_edges * 0.8) :]

    def initialize_model(self, global_state_dict=None):
        """Create or load local model."""
        self.local_model = FraudGNN(
            in_channels=self.graph_data.x.size(1),
            hidden_channels=64,
            edge_attr_dim=self.graph_data.edge_attr.size(1),
        ).to(self.device)
        if global_state_dict:
            self.local_model.load_state_dict(global_state_dict)

    def train_local(self, epochs: int = 2, lr: float = 0.001):
        """Train model locally on bank's data."""
        optimizer = torch.optim.Adam(self.local_model.parameters(), lr=lr)
        criterion = torch.nn.BCEWithLogitsLoss()

        self.local_model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.local_model(self.graph_data.x, self.graph_data.edge_index, self.graph_data.edge_attr)
            loss = criterion(logits[self.train_idx], self.graph_data.y[self.train_idx].float())
            loss.backward()
            optimizer.step()

        self.evaluate_local()

    def evaluate_local(self):
        """Evaluate local model on test set."""
        self.local_model.eval()
        with torch.no_grad():
            logits = self.local_model(self.graph_data.x, self.graph_data.edge_index, self.graph_data.edge_attr)
            preds = (torch.sigmoid(logits[self.test_idx]) > 0.5).long().cpu().numpy()
            truth = self.graph_data.y[self.test_idx].cpu().numpy()
        self.local_metrics = classification_report(preds, truth)
        return self.local_metrics

    def get_model_weights(self):
        """Return current model weights."""
        return self.local_model.state_dict()


class FederatedLearningSimulation:
    """Orchestrates federated learning across multiple bank clients."""

    BANK_NAMES = ["Bank A", "Bank B", "Bank C"]

    def __init__(self, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clients = []
        self.global_model = None
        self.history = []
        self.global_test_data = None
        self.global_test_idx = None

    def initialize_clients(self, df):
        """Split data among banks and initialize clients."""
        self.clients = []
        subset_size = len(df) // len(self.BANK_NAMES)

        for idx, bank_name in enumerate(self.BANK_NAMES):
            start = idx * subset_size
            end = None if idx == len(self.BANK_NAMES) - 1 else (idx + 1) * subset_size
            client_df = df.iloc[start:end].reset_index(drop=True)

            client = BankClient(bank_name, client_df, device=self.device)
            client.prepare_data()
            self.clients.append(client)

        self.global_test_data = build_graph_data(df).to(self.device)
        num_edges = self.global_test_data.edge_index.size(1)
        indices = torch.randperm(num_edges, device=self.device)
        self.global_test_idx = indices[int(num_edges * 0.8) :]

    def initialize_global_model(self):
        """Create initial global model."""
        in_channels = self.clients[0].graph_data.x.size(1)
        edge_attr_dim = self.clients[0].graph_data.edge_attr.size(1)
        self.global_model = FraudGNN(
            in_channels=in_channels,
            hidden_channels=64,
            edge_attr_dim=edge_attr_dim,
        ).to(self.device)

        for client in self.clients:
            client.initialize_model(self.global_model.state_dict())

    def secure_aggregation(self, weights_list):
        """Aggregate weights from all clients (secure averaging)."""
        aggregated = {}
        num_clients = len(weights_list)
        for key in weights_list[0].keys():
            aggregated[key] = sum(w[key] for w in weights_list) / num_clients
        return aggregated

    def evaluate_global_model(self):
        """Evaluate global model on global test set."""
        self.global_model.eval()
        with torch.no_grad():
            logits = self.global_model(
                self.global_test_data.x,
                self.global_test_data.edge_index,
                self.global_test_data.edge_attr,
            )
            preds = (torch.sigmoid(logits[self.global_test_idx]) > 0.5).long().cpu().numpy()
            truth = self.global_test_data.y[self.global_test_idx].cpu().numpy()
        return classification_report(preds, truth)

    def run_simulation(self, rounds: int = 3, local_epochs: int = 2, lr: float = 0.001):
        """Execute federated learning simulation."""
        self.initialize_global_model()

        for round_num in range(1, rounds + 1):
            round_data = {
                "round": round_num,
                "local_accuracies": {},
                "data_samples": {},
                "global_accuracy": None,
                "global_metrics": None,
            }

            client_weights = []
            for client in self.clients:
                client.train_local(epochs=local_epochs, lr=lr)
                client_weights.append(client.get_model_weights())

                round_data["local_accuracies"][client.name] = round(
                    client.local_metrics.get("accuracy", 0.0), 4
                )
                round_data["data_samples"][client.name] = client.num_samples

            aggregated_weights = self.secure_aggregation(client_weights)
            self.global_model.load_state_dict(aggregated_weights)

            for client in self.clients:
                client.initialize_model(aggregated_weights)

            global_metrics = self.evaluate_global_model()
            round_data["global_accuracy"] = round(global_metrics.get("accuracy", 0.0), 4)
            round_data["global_metrics"] = global_metrics

            self.history.append(round_data)

        return self.global_model, self.history, global_metrics

    def get_summary(self):
        """Return a summary of the simulation."""
        return {
            "total_rounds": len(self.history),
            "clients": self.BANK_NAMES,
            "final_global_accuracy": self.history[-1]["global_accuracy"] if self.history else 0.0,
            "history": self.history,
        }


class FederatedTrainer:
    """Legacy API for backward compatibility."""

    def __init__(self, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _split_clients(self, df, num_clients=4):
        chunks = []
        subset_size = len(df) // num_clients
        for i in range(num_clients):
            start = i * subset_size
            end = None if i == num_clients - 1 else (i + 1) * subset_size
            chunks.append(df.iloc[start:end].reset_index(drop=True))
        return chunks

    def _prepare_client_data(self, client_df):
        data = build_graph_data(client_df)
        return data.to(self.device)

    def _train_local(self, model, data, train_idx, epochs, lr):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.BCEWithLogitsLoss()

        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = model(data.x, data.edge_index, data.edge_attr)
            loss = criterion(logits[train_idx], data.y[train_idx].float())
            loss.backward()
            optimizer.step()
        return model.state_dict()

    def _aggregate_models(self, weights_list):
        aggregated = {}
        for k in weights_list[0].keys():
            aggregated[k] = sum(w[k] for w in weights_list) / len(weights_list)
        return aggregated

    def federated_train(self, df, num_clients=4, rounds=3, local_epochs=2, lr=0.001):
        client_dfs = self._split_clients(df, num_clients)
        global_data = build_graph_data(df).to(self.device)
        global_model = FraudGNN(
            in_channels=global_data.x.size(1),
            hidden_channels=64,
            edge_attr_dim=global_data.edge_attr.size(1),
        ).to(self.device)

        train_size = int(global_data.edge_index.size(1) * 0.8)
        indices = torch.randperm(global_data.edge_index.size(1), device=self.device)
        train_idx = indices[:train_size]
        test_idx = indices[train_size:]

        history = []
        for round_num in range(1, rounds + 1):
            client_weights = []
            for client_df in client_dfs:
                client_data = self._prepare_client_data(client_df)
                local_model = FraudGNN(
                    in_channels=client_data.x.size(1),
                    hidden_channels=64,
                    edge_attr_dim=client_data.edge_attr.size(1),
                ).to(self.device)
                local_model.load_state_dict(global_model.state_dict())
                weights = self._train_local(
                    local_model, client_data, train_idx[: client_data.edge_index.size(1)], local_epochs, lr
                )
                client_weights.append(weights)

            aggregated_weights = self._aggregate_models(client_weights)
            global_model.load_state_dict(aggregated_weights)
            metrics = self._evaluate_model(global_model, global_data, train_idx, test_idx)
            history.append({"round": round_num, **metrics})

        return global_model, history, metrics

    def _evaluate_model(self, model, data, train_idx, test_idx):
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index, data.edge_attr)
            preds = (torch.sigmoid(logits[test_idx]) > 0.5).long().cpu().numpy()
            truth = data.y[test_idx].cpu().numpy()
        report = classification_report(preds, truth)
        return report
