import csv
import os
import random
from datetime import datetime, timedelta

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "transactions.csv")
NUM_RECORDS = 10000
FRAUD_RATE = 0.015

locations = [
    "New York, USA",
    "London, UK",
    "Singapore, SG",
    "Tokyo, JP",
    "Berlin, DE",
    "Toronto, CA",
    "Sydney, AU",
    "Dubai, AE",
    "Paris, FR",
    "San Francisco, USA",
]

transaction_types = [
    "payment",
    "transfer",
    "withdrawal",
    "deposit",
    "purchase",
    "refund",
    "bill",
    "salary",
]

accounts = [f"ACC{str(i).zfill(6)}" for i in range(1, 2501)]


def generate_timestamp(index: int) -> str:
    base_time = datetime.utcnow() - timedelta(days=365)
    delta_minutes = index * 2
    return (base_time + timedelta(minutes=delta_minutes)).isoformat()


def generate_transaction(i: int):
    sender = random.choice(accounts)
    receiver = random.choice([a for a in accounts if a != sender])
    amount = round(random.uniform(5.0, 15000.0), 2)
    timestamp = generate_timestamp(i)
    location = random.choice(locations)
    transaction_type = random.choice(transaction_types)
    fraud_label = 1 if random.random() < FRAUD_RATE else 0

    return {
        "sender": sender,
        "receiver": receiver,
        "amount": amount,
        "timestamp": timestamp,
        "location": location,
        "transaction_type": transaction_type,
        "fraud_label": fraud_label,
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, mode="w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "sender",
            "receiver",
            "amount",
            "timestamp",
            "location",
            "transaction_type",
            "fraud_label",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(NUM_RECORDS):
            writer.writerow(generate_transaction(i))

    print(f"Generated {NUM_RECORDS} transactions and saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
