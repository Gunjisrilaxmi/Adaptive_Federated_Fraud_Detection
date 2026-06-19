import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple


class FraudDetectionService:
    """
    Comprehensive fraud detection service that analyzes transactions
    using multiple detection techniques.
    """

    ALERT_LEVELS = {
        "LOW": 0,
        "MEDIUM": 1,
        "HIGH": 2,
        "CRITICAL": 3,
    }

    def __init__(self, transactions_df: pd.DataFrame):
        self.df = transactions_df.copy()
        self.alerts = []
        self._prepare_data()

    def _prepare_data(self):
        """Prepare transaction data for analysis."""
        if "timestamp" in self.df.columns:
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
        
        self._source_col = "sender" if "sender" in self.df.columns else "source_account"
        self._target_col = "receiver" if "receiver" in self.df.columns else "target_account"
        self._label_col = "fraud_label" if "fraud_label" in self.df.columns else "label"

    def detect_unusual_amounts(self) -> Dict[str, float]:
        """
        Detect transactions with unusual amounts.
        Flags transactions significantly above/below normal for the account.
        """
        amount_stats = self.df.groupby(self._source_col)["amount"].agg(
            ["mean", "std", "min", "max"]
        )
        
        unusual_scores = {}
        for idx, row in self.df.iterrows():
            sender = row[self._source_col]
            amount = row["amount"]
            
            if sender in amount_stats.index:
                mean = amount_stats.loc[sender, "mean"]
                std = amount_stats.loc[sender, "std"]
                
                if std > 0:
                    z_score = abs((amount - mean) / std)
                    unusual_scores[idx] = min(1.0, z_score / 3.0)
                else:
                    unusual_scores[idx] = 1.0 if amount != mean else 0.0
            else:
                unusual_scores[idx] = 0.5
        
        return unusual_scores

    def detect_rapid_transfers(self, time_window_minutes: int = 30) -> Dict[str, float]:
        """
        Detect rapid consecutive transfers from same account.
        Flags accounts making multiple transactions in short time period.
        """
        rapid_scores = {}
        
        sender_transactions = self.df.groupby(self._source_col)
        
        for sender, group in sender_transactions:
            if "timestamp" in self.df.columns:
                group = group.sort_values("timestamp")
                time_diffs = group["timestamp"].diff().dt.total_seconds() / 60
                
                rapid_txns = (time_diffs < time_window_minutes).sum()
                rapid_rate = rapid_txns / max(1, len(group) - 1)
                
                for idx in group.index:
                    rapid_scores[idx] = min(1.0, rapid_rate)
            else:
                for idx in group.index:
                    rapid_scores[idx] = 0.0
        
        return rapid_scores

    def detect_suspicious_connections(self) -> Dict[str, float]:
        """
        Detect suspicious patterns in account connections.
        Flags accounts connected to known fraud accounts or high-risk networks.
        """
        connection_scores = {}
        
        try:
            import networkx as nx
            from utils.graph_builder import build_networkx_graph
            
            graph = build_networkx_graph(self.df)
            
            fraud_accounts = set(
                self.df[self.df[self._label_col] == 1][self._source_col].unique()
            )
            
            for idx, row in self.df.iterrows():
                sender = row[self._source_col]
                receiver = row[self._target_col]
                
                connection_risk = 0.0
                
                if sender in fraud_accounts:
                    connection_risk += 0.5
                if receiver in fraud_accounts:
                    connection_risk += 0.3
                
                try:
                    if nx.has_path(graph, sender, receiver):
                        path_length = nx.shortest_path_length(graph, sender, receiver)
                        if path_length <= 2:
                            connection_risk += 0.2
                except:
                    pass
                
                connection_scores[idx] = min(1.0, connection_risk)
        except ImportError:
            for idx in range(len(self.df)):
                connection_scores[idx] = 0.0
        
        return connection_scores

    def detect_graph_anomalies(self) -> Dict[str, float]:
        """
        Detect anomalies in transaction graph structure.
        Flags unusual patterns like star topology, dense clusters, etc.
        """
        try:
            import networkx as nx
            from utils.graph_builder import build_networkx_graph
            
            graph = build_networkx_graph(self.df)
            
            in_degree = dict(graph.in_degree())
            out_degree = dict(graph.out_degree())
            
            degree_threshold_high = np.percentile(list(out_degree.values()), 90)
            degree_threshold_low = np.percentile(list(in_degree.values()), 10)
            
            anomaly_scores = {}
            
            for idx, row in self.df.iterrows():
                sender = row[self._source_col]
                receiver = row[self._target_col]
                
                anomaly_score = 0.0
                
                sender_out = out_degree.get(sender, 0)
                if sender_out > degree_threshold_high:
                    anomaly_score += 0.4
                
                receiver_in = in_degree.get(receiver, 0)
                if receiver_in < degree_threshold_low:
                    anomaly_score += 0.2
                
                try:
                    neighbors = len(list(graph.successors(sender)))
                    if neighbors > 20:
                        anomaly_score += 0.3
                except:
                    pass
                
                anomaly_scores[idx] = min(1.0, anomaly_score)
        except ImportError:
            anomaly_scores = {idx: 0.0 for idx in range(len(self.df))}
        
        return anomaly_scores

    def compute_fraud_score(
        self,
        weights: Dict[str, float] = None,
    ) -> pd.Series:
        """
        Compute composite fraud score using weighted combination of detection methods.
        """
        if weights is None:
            weights = {
                "unusual_amount": 0.25,
                "rapid_transfer": 0.20,
                "suspicious_connection": 0.30,
                "graph_anomaly": 0.25,
            }

        unusual = self.detect_unusual_amounts()
        rapid = self.detect_rapid_transfers()
        connections = self.detect_suspicious_connections()
        anomalies = self.detect_graph_anomalies()

        fraud_scores = pd.Series(0.0, index=self.df.index)

        for idx in self.df.index:
            fraud_scores[idx] = (
                weights["unusual_amount"] * unusual.get(idx, 0.0)
                + weights["rapid_transfer"] * rapid.get(idx, 0.0)
                + weights["suspicious_connection"] * connections.get(idx, 0.0)
                + weights["graph_anomaly"] * anomalies.get(idx, 0.0)
            )

        return fraud_scores

    def compute_risk_score(self, fraud_scores: pd.Series) -> pd.Series:
        """
        Compute risk score adjusted for transaction amount.
        Higher amounts carry higher risk.
        """
        amount_normalized = (self.df["amount"] - self.df["amount"].min()) / (
            self.df["amount"].max() - self.df["amount"].min() + 1e-6
        )

        risk_scores = 0.6 * fraud_scores + 0.4 * amount_normalized
        return risk_scores

    def assign_alert_level(
        self, risk_scores: pd.Series, thresholds: Dict[str, float] = None
    ) -> pd.Series:
        """
        Assign alert level based on risk score.
        """
        if thresholds is None:
            thresholds = {
                "LOW": 0.3,
                "MEDIUM": 0.5,
                "HIGH": 0.7,
                "CRITICAL": 0.85,
            }

        alert_levels = pd.Series("LOW", index=self.df.index, dtype="object")

        for level in ["CRITICAL", "HIGH", "MEDIUM"]:
            alert_levels[risk_scores >= thresholds[level]] = level

        return alert_levels

    def generate_alerts(
        self, min_alert_level: str = "MEDIUM"
    ) -> List[Dict]:
        """
        Generate fraud alerts for transactions exceeding threshold.
        """
        fraud_scores = self.compute_fraud_score()
        risk_scores = self.compute_risk_score(fraud_scores)
        alert_levels = self.assign_alert_level(risk_scores)

        self.df["fraud_score"] = fraud_scores
        self.df["risk_score"] = risk_scores
        self.df["alert_level"] = alert_levels

        threshold = self.ALERT_LEVELS.get(min_alert_level, 1)
        alert_rows = self.df[
            self.df["alert_level"].apply(lambda x: self.ALERT_LEVELS.get(x, 0))
            >= threshold
        ]

        alerts = []
        for idx, row in alert_rows.iterrows():
            alert = {
                "transaction_id": row.get(self._source_col + "_id", f"TXN{idx}"),
                "sender": row[self._source_col],
                "receiver": row[self._target_col],
                "amount": float(row["amount"]),
                "timestamp": str(row.get("timestamp", "N/A")),
                "fraud_score": round(float(row["fraud_score"]), 4),
                "risk_score": round(float(row["risk_score"]), 4),
                "alert_level": row["alert_level"],
                "reason": self._generate_alert_reason(idx, fraud_scores, risk_scores),
            }
            alerts.append(alert)

        self.alerts = alerts
        return alerts

    def _generate_alert_reason(
        self, idx: int, fraud_scores: pd.Series, risk_scores: pd.Series
    ) -> str:
        """Generate human-readable reason for alert."""
        reasons = []

        unusual = self.detect_unusual_amounts()
        if unusual.get(idx, 0.0) > 0.6:
            reasons.append("Unusual transaction amount")

        rapid = self.detect_rapid_transfers()
        if rapid.get(idx, 0.0) > 0.6:
            reasons.append("Rapid transfers detected")

        connections = self.detect_suspicious_connections()
        if connections.get(idx, 0.0) > 0.5:
            reasons.append("Suspicious account connections")

        anomalies = self.detect_graph_anomalies()
        if anomalies.get(idx, 0.0) > 0.5:
            reasons.append("Graph anomalies detected")

        return "; ".join(reasons) if reasons else "High risk score"

    def get_high_risk_accounts(self, top_n: int = 10) -> List[Dict]:
        """Identify accounts with highest fraud risk."""
        fraud_scores = self.compute_fraud_score()
        self.df["fraud_score"] = fraud_scores

        sender_risk = (
            self.df.groupby(self._source_col)["fraud_score"]
            .agg(["mean", "max", "count"])
            .sort_values("mean", ascending=False)
            .head(top_n)
        )

        high_risk = []
        for account, row in sender_risk.iterrows():
            high_risk.append(
                {
                    "account": account,
                    "avg_fraud_score": round(float(row["mean"]), 4),
                    "max_fraud_score": round(float(row["max"]), 4),
                    "transactions": int(row["count"]),
                }
            )

        return high_risk

    def get_summary(self) -> Dict:
        """Get comprehensive summary of fraud detection analysis."""
        fraud_scores = self.compute_fraud_score()
        risk_scores = self.compute_risk_score(fraud_scores)
        alert_levels = self.assign_alert_level(risk_scores)

        alert_counts = alert_levels.value_counts().to_dict()

        return {
            "total_transactions": len(self.df),
            "avg_fraud_score": round(float(fraud_scores.mean()), 4),
            "avg_risk_score": round(float(risk_scores.mean()), 4),
            "alert_summary": {
                "critical": alert_counts.get("CRITICAL", 0),
                "high": alert_counts.get("HIGH", 0),
                "medium": alert_counts.get("MEDIUM", 0),
                "low": alert_counts.get("LOW", 0),
            },
            "high_risk_accounts": self.get_high_risk_accounts(5),
        }
