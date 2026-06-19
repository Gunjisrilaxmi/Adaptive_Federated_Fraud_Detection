import pandas as pd
import networkx as nx


def _resolve_columns(transactions):
    if "sender" in transactions.columns and "receiver" in transactions.columns:
        source_col = "sender"
        target_col = "receiver"
    else:
        source_col = "source_account"
        target_col = "target_account"

    if "fraud_label" in transactions.columns:
        label_col = "fraud_label"
    else:
        label_col = "label"

    return source_col, target_col, label_col


def build_networkx_graph(transactions):
    source_col, target_col, _ = _resolve_columns(transactions)

    graph = nx.from_pandas_edgelist(
        transactions,
        source=source_col,
        target=target_col,
        edge_attr=True,
        create_using=nx.DiGraph(),
    )

    return graph


def summarize_graph(transactions):
    graph = build_networkx_graph(transactions)

    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "connected_components": nx.number_weakly_connected_components(graph),
        "average_degree": (
            sum(dict(graph.degree()).values()) / graph.number_of_nodes()
            if graph.number_of_nodes()
            else 0
        ),
    }


def build_graph_data(transactions):
    source_col, target_col, label_col = _resolve_columns(transactions)

    return {
        "nodes": len(
            pd.unique(
                transactions[[source_col, target_col]].values.ravel()
            )
        ),
        "edges": len(transactions),
        "fraud_count": int(transactions[label_col].sum()),
    }