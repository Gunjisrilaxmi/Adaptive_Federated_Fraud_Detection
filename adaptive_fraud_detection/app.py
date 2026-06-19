import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template, jsonify, request
import pandas as pd

from models.federated_learning import FederatedTrainer, FederatedLearningSimulation
from models.fraud_detector import FraudDetector
from utils.graph_builder import build_networkx_graph, summarize_graph
from services.fraud_detection_service import FraudDetectionService
from data.synthetic_data_generator import generate_synthetic_transactions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "database.db")
TRANSACTION_CSV_PATH = os.path.join(BASE_DIR, "data", "transactions.csv")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["JSON_SORT_KEYS"] = False
app.config["LATEST_METRICS"] = {}


def init_db():
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            source_account TEXT,
            target_account TEXT,
            amount REAL,
            timestamp TEXT,
            feature1 REAL,
            feature2 REAL,
            label INTEGER
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS training_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trained_at TEXT,
            rounds INTEGER,
            clients INTEGER,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1 REAL
        )
        """
    )
    conn.commit()
    conn.close()


def sync_transactions_to_db():
    if not os.path.exists(TRANSACTION_CSV_PATH):
        generate_synthetic_transactions(TRANSACTION_CSV_PATH, num_records=1200)

    df = pd.read_csv(TRANSACTION_CSV_PATH)
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    for row in df.itertuples(index=False):
        cursor.execute(
            """
            INSERT OR IGNORE INTO transactions (
                transaction_id,
                source_account,
                target_account,
                amount,
                timestamp,
                feature1,
                feature2,
                label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row.transaction_id),
                row.source_account,
                row.target_account,
                float(row.amount),
                row.timestamp,
                float(row.feature1),
                float(row.feature2),
                int(row.label),
            ),
        )

    conn.commit()
    conn.close()


def load_transactions(limit=20):
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT transaction_id, source_account, target_account, amount, timestamp, label FROM transactions ORDER BY timestamp DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "transaction_id": row[0],
            "source_account": row[1],
            "target_account": row[2],
            "amount": row[3],
            "timestamp": row[4],
            "label": bool(row[5]),
        }
        for row in rows
    ]


def persist_training_metrics(metrics, rounds, clients):
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO training_metrics (trained_at, rounds, clients, accuracy, precision, recall, f1) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            datetime.utcnow().isoformat(),
            int(rounds),
            int(clients),
            metrics.get("accuracy", 0.0),
            metrics.get("precision", 0.0),
            metrics.get("recall", 0.0),
            metrics.get("f1", 0.0),
        ),
    )
    conn.commit()
    conn.close()



def initialize_app():
    init_db()
    sync_transactions_to_db()


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/network-graph")
def api_network_graph():
    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        fraud_detector = FraudDetectionService(df)
        fraud_summary = fraud_detector.get_summary()
        high_risk_accounts = {item["account"] for item in fraud_summary["high_risk_accounts"]}

        source_col = "sender" if "sender" in df.columns else "source_account"
        target_col = "receiver" if "receiver" in df.columns else "target_account"
        label_col = "fraud_label" if "fraud_label" in df.columns else "label"

        all_accounts = set(df[source_col].unique()) | set(df[target_col].unique())
        bank_names = {"Bank A", "Bank B", "Bank C"}
        fraud_accounts = set(df[df[label_col] == 1][source_col].unique())

        nodes = []
        for account in all_accounts:
            if account in bank_names:
                node_type = "bank"
                color = "#3b82f6"
            elif account in fraud_accounts:
                node_type = "fraud"
                color = "#ef4444"
            else:
                node_type = "normal"
                color = "#22c55e"

            risk_score = 0.0
            if account in high_risk_accounts:
                for item in fraud_summary["high_risk_accounts"]:
                    if item["account"] == account:
                        risk_score = item["avg_fraud_score"]
                        break

            nodes.append({
                "id": account,
                "type": node_type,
                "color": color,
                "risk_score": risk_score,
            })

        edges = []
        fraud_count = 0
        for _, row in df.iterrows():
            source = row[source_col]
            target = row[target_col]
            amount = float(row["amount"])
            is_fraud = int(row.get(label_col, 0))

            if is_fraud:
                fraud_count += 1

            edges.append({
                "source": source,
                "target": target,
                "amount": amount,
                "fraud": is_fraud,
            })

        return jsonify({
            "nodes": nodes,
            "edges": edges[:500],
            "fraud_count": fraud_count,
            "total_nodes": len(nodes),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/graph")
def api_graph():
    df = pd.read_csv(TRANSACTION_CSV_PATH)
    graph = build_networkx_graph(df)
    summary = summarize_graph(df)
    nodes = list(graph.nodes())
    edges = [
        {"source": u, "target": v, **graph.get_edge_data(u, v)}
        for u, v in graph.edges()
    ]
    return jsonify({"summary": summary, "nodes": nodes, "edges": edges})


def get_recent_transactions(limit=20):
    return load_transactions(limit)


def get_fraud_alerts(limit=10):
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT transaction_id, source_account, target_account, amount, timestamp, feature1, feature2, label FROM transactions WHERE label = 1 ORDER BY amount DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "transaction_id": row[0],
            "source_account": row[1],
            "target_account": row[2],
            "amount": row[3],
            "timestamp": row[4],
            "feature1": row[5],
            "feature2": row[6],
            "label": bool(row[7]),
        }
        for row in rows
    ]


def get_latest_training_status():
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT trained_at, rounds, clients, accuracy, precision, recall, f1 FROM training_metrics ORDER BY id DESC LIMIT 1"
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return {
            "trained_at": None,
            "rounds": 0,
            "clients": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    return {
        "trained_at": row[0],
        "rounds": row[1],
        "clients": row[2],
        "accuracy": row[3],
        "precision": row[4],
        "recall": row[5],
        "f1": row[6],
    }


@app.route("/api/dashboard")
def api_dashboard():
    df = pd.read_csv(TRANSACTION_CSV_PATH)
    graph_summary = summarize_graph(df)
    transactions = get_recent_transactions(15)
    fraud_alerts = get_fraud_alerts(8)
    model_performance = app.config.get("LATEST_METRICS", {}).get("metrics") or FraudDetector(TRANSACTION_CSV_PATH).evaluate()
    status = get_latest_training_status()
    
    try:
        fraud_detector = FraudDetectionService(df)
        fraud_summary = fraud_detector.get_summary()
    except:
        fraud_summary = {"alert_summary": {"critical": 0, "high": 0, "medium": 0, "low": 0}}

    return jsonify(
        {
            "graph_summary": graph_summary,
            "recent_transactions": transactions,
            "fraud_alerts": fraud_alerts,
            "model_performance": model_performance,
            "federated_status": status,
            "fraud_summary": fraud_summary,
        }
    )


@app.route("/api/transactions")
def api_transactions():
    return jsonify(
        {
            "transactions": get_recent_transactions(20),
            "total_transactions": len(pd.read_csv(TRANSACTION_CSV_PATH)),
        }
    )


@app.route("/api/fraud-alerts")
def api_fraud_alerts():
    alerts = get_fraud_alerts(20)
    return jsonify({"alerts": alerts, "count": len(alerts)})


@app.route("/api/model-performance")
def api_model_performance():
    metrics = app.config.get("LATEST_METRICS", {}).get("metrics")
    history = app.config.get("LATEST_METRICS", {}).get("history", [])
    if not metrics:
        metrics = FraudDetector(TRANSACTION_CSV_PATH).evaluate()

    return jsonify({"metrics": metrics, "training_history": history})


@app.route("/api/federated-status")
def api_federated_status():
    status = get_latest_training_status()
    history = app.config.get("LATEST_METRICS", {}).get("history", [])
    return jsonify({"status": status, "round_history": history})


@app.route("/api/metrics")
def api_metrics():
    if app.config["LATEST_METRICS"]:
        return jsonify(app.config["LATEST_METRICS"])

    detector = FraudDetector(TRANSACTION_CSV_PATH)
    results = detector.evaluate()
    data = {
        "metrics": results,
        "summary": {
            "message": "Model evaluation from baseline graph data",
        },
    }
    app.config["LATEST_METRICS"] = data
    return jsonify(data)


@app.route("/api/train", methods=["POST"])
def api_train():
    payload = request.get_json(force=True) if request.data else {}
    rounds = int(payload.get("rounds", 3))
    clients = int(payload.get("clients", 4))
    local_epochs = int(payload.get("local_epochs", 2))
    learning_rate = float(payload.get("learning_rate", 0.001))

    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        trainer = FederatedTrainer(device="cpu")
        global_model, history, metrics = trainer.federated_train(
            df,
            num_clients=clients,
            rounds=rounds,
            local_epochs=local_epochs,
            lr=learning_rate,
        )
        app.config["LATEST_METRICS"] = {
            "metrics": metrics,
            "history": history,
            "summary": {
                "rounds": rounds,
                "clients": clients,
                "local_epochs": local_epochs,
            },
        }
        persist_training_metrics(metrics, rounds, clients)
        return jsonify(app.config["LATEST_METRICS"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/federated-simulation", methods=["POST"])
def api_federated_simulation():
    payload = request.get_json(force=True) if request.data else {}
    rounds = int(payload.get("rounds", 3))
    local_epochs = int(payload.get("local_epochs", 2))
    learning_rate = float(payload.get("learning_rate", 0.001))

    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        simulation = FederatedLearningSimulation(device="cpu")
        simulation.initialize_clients(df)
        global_model, history, metrics = simulation.run_simulation(
            rounds=rounds,
            local_epochs=local_epochs,
            lr=learning_rate,
        )
        summary = simulation.get_summary()
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/fraud-detection/alerts")
def api_fraud_alerts_detection():
    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        detector = FraudDetectionService(df)
        alerts = detector.generate_alerts(min_alert_level="MEDIUM")
        return jsonify({
            "total_alerts": len(alerts),
            "alerts": alerts[:50],
            "timestamp": datetime.utcnow().isoformat()
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/fraud-detection/high-risk-accounts")
def api_high_risk_accounts():
    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        detector = FraudDetectionService(df)
        high_risk = detector.get_high_risk_accounts(top_n=15)
        return jsonify({
            "high_risk_accounts": high_risk,
            "timestamp": datetime.utcnow().isoformat()
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/fraud-detection/summary")
def api_fraud_detection_summary():
    try:
        df = pd.read_csv(TRANSACTION_CSV_PATH)
        detector = FraudDetectionService(df)
        summary = detector.get_summary()
        return jsonify({
            "summary": summary,
            "timestamp": datetime.utcnow().isoformat()
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    initialize_app()
    app.run(host="0.0.0.0", port=5000, debug=False)
