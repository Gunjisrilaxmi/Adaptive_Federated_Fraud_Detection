import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from models.federated_learning import FederatedLearningSimulation
from data.generate_transactions import main as generate_transactions_data


def display_simulation_results(summary):
    """Display comprehensive simulation results."""
    print("\n" + "=" * 80)
    print("ADAPTIVE FEDERATED LEARNING SIMULATION - FRAUD DETECTION NETWORK")
    print("=" * 80 + "\n")

    print(f"Total Rounds: {summary['total_rounds']}")
    print(f"Participating Banks: {', '.join(summary['clients'])}")
    print(f"Final Global Accuracy: {summary['final_global_accuracy']:.4f}\n")

    for round_data in summary["history"]:
        print(f"\n{'─' * 80}")
        print(f"ROUND {round_data['round']}")
        print(f"{'─' * 80}")

        print("\n📊 LOCAL TRAINING METRICS:")
        print(f"  {'Bank':<15} {'Accuracy':<15} {'Data Samples':<15}")
        print(f"  {'-' * 45}")
        for bank_name, accuracy in round_data["local_accuracies"].items():
            samples = round_data["data_samples"].get(bank_name, 0)
            print(f"  {bank_name:<15} {accuracy:<15.4f} {samples:<15}")

        print(f"\n🌐 GLOBAL MODEL AGGREGATION:")
        global_metrics = round_data["global_metrics"]
        print(f"  Global Accuracy:  {round_data['global_accuracy']:.4f}")
        print(f"  Global Precision: {global_metrics.get('precision', 0.0):.4f}")
        print(f"  Global Recall:    {global_metrics.get('recall', 0.0):.4f}")
        print(f"  Global F1 Score:  {global_metrics.get('f1', 0.0):.4f}")

    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE")
    print("=" * 80 + "\n")


def main():
    print("Initializing Federated Learning Simulation...\n")

    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "data", "transactions.csv")

    if not os.path.exists(data_path):
        print(f"Generating synthetic transactions at {data_path}...")
        generate_transactions_data()

    print(f"Loading transaction data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} transactions\n")

    simulation = FederatedLearningSimulation(device="cpu")

    print("Initializing federated clients:")
    simulation.initialize_clients(df)
    for client in simulation.clients:
        print(f"  ✓ {client.name} initialized with {client.num_samples} samples")

    print("\nStarting federated learning simulation...")
    print("  - 3 Rounds")
    print("  - 2 Local Epochs per Round")
    print("  - Learning Rate: 0.001")
    print("  - Secure Aggregation: Weight Averaging\n")

    global_model, history, final_metrics = simulation.run_simulation(
        rounds=3, local_epochs=2, lr=0.001
    )

    summary = simulation.get_summary()
    display_simulation_results(summary)


if __name__ == "__main__":
    main()
