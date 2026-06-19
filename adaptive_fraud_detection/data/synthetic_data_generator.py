import csv
import os
import random
from datetime import datetime, timedelta


def generate_synthetic_transactions(output_path: str, num_records: int = 1000):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    accounts = [f"ACCT{str(i).zfill(4)}" for i in range(1, 151)]
    start_time = datetime.utcnow() - timedelta(days=30)

    with open(output_path, mode="w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "transaction_id",
            "source_account",
            "target_account",
            "amount",
            "timestamp",
            "feature1",
            "feature2",
            "label",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(1, num_records + 1):
            source = random.choice(accounts)
            target = random.choice([a for a in accounts if a != source])
            amount = round(random.uniform(10.0, 5000.0), 2)
            timestamp = (start_time + timedelta(minutes=idx * 30)).isoformat()
            feature1 = round(random.random(), 5)
            feature2 = round(random.random(), 5)
            label = 1 if random.random() < (0.05 if amount > 3000 else 0.02) else 0

            writer.writerow(
                {
                    "transaction_id": f"TXN{idx:06d}",
                    "source_account": source,
                    "target_account": target,
                    "amount": amount,
                    "timestamp": timestamp,
                    "feature1": feature1,
                    "feature2": feature2,
                    "label": label,
                }
            )
