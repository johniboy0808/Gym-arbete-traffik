import torch
import torch.nn as nn


def get_device():
    try:
        import torch_directml
        d = torch_directml.device()
        print("[Device] AMD GPU via DirectML")
        return d
    except Exception:

        torch.set_num_threads(torch.get_num_threads())
        print(f"[Device] CPU ({torch.get_num_threads()} kärnor)")
        return torch.device("cpu")

device = get_device()


class TrafficModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(5, 32),    # 4 riktningar → 32 noder
            nn.ReLU(),
            nn.Linear(32, 16),   # 32 → 16 noder
            nn.ReLU(),
            nn.Linear(16, 8),    # 16 → 8 noder
            nn.ReLU(),
            nn.Linear(8, 1)      # 8 → 1 output (gröntid)
        )

    def forward(self, x):
        return self.network(x)


def load_model(path="traffic_model.pth"):
    """Laddar en sparad modell och sätter den i evalueringsläge."""
    model = TrafficModel()
    model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
    model.to(device)
    model.eval()
    return model


def predict_green_time(model, counts, active):
    
    with torch.no_grad():
        x = torch.tensor(counts + [active], dtype=torch.float32).unsqueeze(0)
        raw = model(x).item()
    
    return max(4, min(40, int(raw)))