import csv
import os
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from traffic_model import TrafficModel


import csv
import random

def generate_training_data(filename="data.csv", num_samples=5000):

    print(f"Genererar {num_samples} träningsexempel...")

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        
        writer.writerow(["right", "down", "left", "up", "active", "green_time"])

        for _ in range(num_samples):
            counts = [random.randint(0, 20) for _ in range(4)]

            active = random.randint(0, 3)
            others = sum(counts) - counts[active]

            green_time = 4 + (counts[active] * 0.4) - (others * 0.1)
            green_time = max(4.0, min(40.0, green_time))  

            writer.writerow(counts + [active, round(green_time, 2)])

    print(f"Data sparad i '{filename}' ({num_samples} rader)\n")





def train(data_file="data.csv", model_file="traffic_model.pth",
          epochs=400, batch_size=64, lr=0.0001):
 

    import pandas as pd
    df = pd.read_csv(data_file, header=0)

   
    if "right" not in df.columns:
        df.columns = ["right", "down", "left", "up", "active","green_time"]

    X = torch.tensor(df[["right", "down", "left", "up", "active"]].values,
                     dtype=torch.float32)
    y = torch.tensor(df["green_time"].values,
                     dtype=torch.float32).unsqueeze(1)

    
    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    
    model = TrafficModel()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print("Tränar modellen...")
    print(f"{'Epoch':>6}  {'Tränings-förlust':>18}  {'Validerings-förlust':>20}")
    print("-" * 50)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()          
            predictions = model(X_batch)   
            loss = loss_fn(predictions, y_batch)
            loss.backward()                
            optimizer.step()               
            train_loss += loss.item() * len(X_batch)

        train_loss /= len(X_train)


        model.eval()
        with torch.no_grad():
            val_preds = model(X_val)
            val_loss = loss_fn(val_preds, y_val).item()


        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_file)

        if epoch % 50 == 0 or epoch == 1:
            print(f"{epoch:>6}  {train_loss:>18.4f}  {val_loss:>20.4f}")

    print("-" * 50)
    print(f"Klar! Bästa valideringsförlust: {best_val_loss:.4f}")
    print(f"Modell sparad i '{model_file}'\n")

    print("Snabbtest (förutsägelser vs förväntat):")
    test_cases = [
        ([0, 0, 0, 2, 0],   "Inga fordon → ~8s"),
        ([10, 2, 1, 1, 1],  "Många höger → längre gröntid höger"),
        ([1, 1, 15, 2, 1],  "Kö vänster → längre gröntid"),
        ([20, 0, 0, 2, 0],  "Max kö en riktning → nära 40s"),
    ]
    model.eval()
    for counts, desc in test_cases:
        x = torch.tensor(counts, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred = model(x).item()
        pred_clipped = max(5, min(40, int(pred)))
        print(f"  {counts}  →  {pred_clipped:>3}s   ({desc})")



if __name__ == "__main__":
    DATA_FILE  = "data.csv"
    MODEL_FILE = "traffic_model.pth"

    if not os.path.exists(DATA_FILE):
        generate_training_data(DATA_FILE, num_samples=5000)
    else:
        print(f"Hittade befintlig '{DATA_FILE}', hoppar över generering.\n")

    train(data_file=DATA_FILE, model_file=MODEL_FILE, epochs=400)