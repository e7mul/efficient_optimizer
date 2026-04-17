"""Phase 1: train depth 2 and 4, save partial cache."""
import time, torch, torch.nn as nn, torch.optim as optim
import numpy as np

torch.set_num_threads(4)

def exact_sawtooth(x, n):
    y = x
    for _ in range(n):
        y = 2.0 * torch.relu(y) - 4.0 * torch.relu(y - 0.5)
    return y

N = 4
x_plot = torch.linspace(0, 1, 2000).unsqueeze(1)
y_tgt  = exact_sawtooth(x_plot, N)
x_tr = torch.linspace(0, 1, 512).unsqueeze(1)
y_tr = exact_sawtooth(x_tr, N)

def make_mlp(depth, width):
    layers, prev = [], 1
    for _ in range(depth):
        layers += [nn.Linear(prev, width), nn.ReLU()]
        prev = width
    layers += [nn.Linear(prev, 1)]
    return nn.Sequential(*layers)

def train(model, x, y, steps=2500, lr=3e-3):
    opt = optim.Adam(model.parameters(), lr=lr)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward(); opt.step(); sch.step()
    return loss.item()

import sys
depths  = [int(d) for d in sys.argv[1].split(",")]
widths  = [4, 16, 64, 128]

out = {}
for d in depths:
    for w in widths:
        torch.manual_seed(0)
        net = make_mlp(d, w)
        t0 = time.time()
        mse = train(net, x_tr, y_tr)
        dt = time.time() - t0
        with torch.no_grad():
            pred = net(x_plot).numpy()
        print(f"d={d} w={w} neurons={d*w} MSE={mse:.2e} time={dt:.1f}s", flush=True)
        out[f"p_{d}_{w}"] = pred
        out[f"mse_{d}_{w}"] = np.array([mse])

np.savez(f"/home/claude/phase_{'_'.join(str(d) for d in depths)}.npz", **out)
print("saved phase")
