"""Iterative neuron pruning for sawtooth approximation.

Starts with an overparameterized single-hidden-layer ReLU MLP and iteratively:
  train -> detect redundant neurons (by kink proximity) -> merge -> reinitialize -> repeat
until the neuron count is minimized.
"""
import dataclasses
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations


@dataclasses.dataclass
class Config:
    # Network
    width: int = 512
    # Sawtooth target
    n_folds: int = 4          # 2^n_folds teeth
    n_train: int = 512
    n_eval: int = 2000
    # Training per cycle
    steps_per_cycle: int = 2500
    lr: float = 3e-3
    # Redundancy detection
    kink_threshold: float = 0.02
    min_cluster_size: int = 2
    # Reinitialization
    reinit_scale: float = 1.0
    # Effective neuron counting
    dead_threshold: float = 1e-3
    # Stopping
    max_cycles: int = 50
    target_mse: float = 1e-4
    patience: int = 5
    # Output
    output_dir: str = "../results"
    seed: int = 42


def exact_sawtooth(x, n):
    """N-fold sawtooth: 2^n teeth on [0,1]. From train_phase.py."""
    y = x
    for _ in range(n):
        y = 2.0 * torch.relu(y) - 4.0 * torch.relu(y - 0.5)
    return y


class MLP(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(1, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.layer2(self.relu(self.layer1(x)))


def merge_clusters(clusters):
    """Merge overlapping sets until no more merges are possible."""
    merged = list(clusters)
    changed = True
    while changed:
        changed = False
        new_merged = []
        for c in merged:
            placed = False
            for i, existing in enumerate(new_merged):
                if c & existing:
                    new_merged[i] = existing | c
                    changed = True
                    placed = True
                    break
            if not placed:
                new_merged.append(c)
        merged = new_merged
    return merged


def detect_redundant_kinks(model, kink_threshold, min_cluster_size):
    """Find clusters of neurons with close kinks and same w1 sign."""
    with torch.no_grad():
        w1 = model.layer1.weight.flatten()
        b1 = model.layer1.bias

        alive = torch.abs(w1) > 1e-8
        kinks = torch.full_like(b1, float('inf'))
        kinks[alive] = -b1[alive] / w1[alive]
        signs = (w1 > 0).int()

        kink_dists = torch.abs(kinks[:, None] - kinks[None, :])
        same_sign = signs[:, None] == signs[None, :]

        redundant = (kink_dists < kink_threshold) & same_sign
        redundant.fill_diagonal_(False)

        # Build clusters from redundant pairs
        clusters = set()
        for i in range(redundant.shape[0]):
            neighbors = torch.nonzero(redundant[i]).flatten().tolist()
            if len(neighbors) >= min_cluster_size - 1:  # -1 because i itself is not in neighbors
                cluster = frozenset([i] + neighbors)
                clusters.add(cluster)

        clusters = [set(c) for c in clusters]
        clusters = merge_clusters(clusters)
        # Filter by min size
        clusters = [c for c in clusters if len(c) >= min_cluster_size]
    return clusters


def merge_and_reinit(model, clusters, reinit_scale):
    """Merge each cluster into one neuron, reinitialize the rest. Returns neurons freed."""
    neurons_freed = 0
    with torch.no_grad():
        for cluster in clusters:
            indexes = torch.tensor(sorted(cluster))

            in_weights = model.layer1.weight[indexes].flatten()
            out_weights = model.layer2.weight[0, indexes].flatten()
            P = torch.dot(in_weights, out_weights)

            if torch.abs(P) < 1e-12:
                # Cluster contributes nothing -- just reinitialize all
                model.layer1.weight[indexes] = (
                    torch.rand(len(indexes), 1) * 2 * reinit_scale - reinit_scale
                )
                model.layer1.bias[indexes] = (
                    torch.rand(len(indexes)) * 2 * reinit_scale - reinit_scale
                )
                model.layer2.weight[0, indexes] = (
                    torch.rand(len(indexes)) * 2 * reinit_scale - reinit_scale
                )
                neurons_freed += len(indexes)
                continue

            # Balanced factorization: w1_new * w2_new = P
            w1_rep = in_weights[0]
            combined_w1 = torch.sign(w1_rep) * torch.sqrt(torch.abs(P))
            combined_w2 = P / combined_w1

            # Preserve kink position of the representative neuron
            if torch.abs(w1_rep) > 1e-10:
                combined_b1 = combined_w1 * (model.layer1.bias[indexes[0]] / w1_rep)
            else:
                # Fallback: use mean kink position
                mean_kink = torch.mean(-model.layer1.bias[indexes] / in_weights)
                combined_b1 = -combined_w1 * mean_kink

            # Assign to first neuron
            model.layer1.weight[indexes[0]] = combined_w1
            model.layer1.bias[indexes[0]] = combined_b1
            model.layer2.weight[0, indexes[0]] = combined_w2

            # Reinitialize the rest
            rest = indexes[1:]
            model.layer1.weight[rest] = (
                torch.rand(len(rest), 1) * 2 * reinit_scale - reinit_scale
            )
            model.layer1.bias[rest] = (
                torch.rand(len(rest)) * 2 * reinit_scale - reinit_scale
            )
            model.layer2.weight[0, rest] = (
                torch.rand(len(rest)) * 2 * reinit_scale - reinit_scale
            )
            neurons_freed += len(rest)

    return neurons_freed


def count_effective(model, dead_threshold, domain=(0.0, 1.0)):
    """Count neurons that contribute: non-negligible weights and kink in domain."""
    with torch.no_grad():
        w1 = model.layer1.weight.flatten()
        b1 = model.layer1.bias
        w2 = model.layer2.weight.flatten()

        alive = torch.abs(w1) > dead_threshold
        has_output = torch.abs(w2) > dead_threshold

        kinks = torch.full_like(b1, float('inf'))
        kinks[alive] = -b1[alive] / w1[alive]
        in_domain = (kinks >= domain[0]) & (kinks <= domain[1])

        effective = alive & has_output & in_domain
    return int(effective.sum().item())


def train_cycle(model, x, y, steps, lr):
    """One training cycle with fresh Adam + CosineAnnealing."""
    opt = optim.Adam(model.parameters(), lr=lr)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        sch.step()
    return loss.item()


def run_experiment(cfg):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    x_tr = torch.linspace(0, 1, cfg.n_train).unsqueeze(1)
    y_tr = exact_sawtooth(x_tr, cfg.n_folds)
    x_eval = torch.linspace(0, 1, cfg.n_eval).unsqueeze(1)
    y_eval = exact_sawtooth(x_eval, cfg.n_folds)

    model = MLP(cfg.width)

    history = {
        'loss_pre': [], 'loss_post': [],
        'effective_pre': [], 'effective_post': [],
        'neurons_freed': [], 'n_clusters': [],
        'predictions': [],
    }

    no_cluster_streak = 0
    stable_count_streak = 0
    prev_effective = None

    for cycle in range(cfg.max_cycles):
        t0 = time.time()

        # Train
        loss = train_cycle(model, x_tr, y_tr, cfg.steps_per_cycle, cfg.lr)
        with torch.no_grad():
            eval_loss = ((model(x_eval) - y_eval) ** 2).mean().item()

        eff_pre = count_effective(model, cfg.dead_threshold)
        history['loss_pre'].append(eval_loss)
        history['effective_pre'].append(eff_pre)

        # Detect and merge
        clusters = detect_redundant_kinks(model, cfg.kink_threshold, cfg.min_cluster_size)
        if clusters:
            freed = merge_and_reinit(model, clusters, cfg.reinit_scale)
            no_cluster_streak = 0
        else:
            freed = 0
            no_cluster_streak += 1

        with torch.no_grad():
            post_loss = ((model(x_eval) - y_eval) ** 2).mean().item()
            pred = model(x_eval).numpy().copy()

        eff_post = count_effective(model, cfg.dead_threshold)
        history['loss_post'].append(post_loss)
        history['effective_post'].append(eff_post)
        history['neurons_freed'].append(freed)
        history['n_clusters'].append(len(clusters))
        history['predictions'].append(pred)

        dt = time.time() - t0
        print(f"Cycle {cycle:3d} | train_loss={eval_loss:.2e} post_merge_loss={post_loss:.2e} "
              f"| eff: {eff_pre}->{eff_post} | clusters={len(clusters)} freed={freed} "
              f"| {dt:.1f}s")

        # Stopping criteria
        if eval_loss < cfg.target_mse:
            print(f"Solved: MSE {eval_loss:.2e} < {cfg.target_mse}")
            break
        if prev_effective is not None and eff_post == prev_effective:
            stable_count_streak += 1
        else:
            stable_count_streak = 0
        if stable_count_streak >= cfg.patience and no_cluster_streak >= cfg.patience:
            print(f"Converged: effective count stable at {eff_post} for {cfg.patience} cycles")
            break
        prev_effective = eff_post

    history['x_eval'] = x_eval.numpy()
    history['y_eval'] = y_eval.numpy()
    history['model'] = model
    return history


def plot_results(history, cfg):
    n_teeth = 2 ** cfg.n_folds
    theoretical_min = 2 * cfg.n_folds

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Loss over cycles
    ax = axes[0, 0]
    cycles = range(len(history['loss_pre']))
    ax.semilogy(list(cycles), history['loss_pre'], 'b-o', markersize=3, label='pre-merge')
    ax.semilogy(list(cycles), history['loss_post'], 'r--s', markersize=3, label='post-merge')
    ax.axhline(cfg.target_mse, color='g', ls=':', label=f'target ({cfg.target_mse:.0e})')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('MSE (log)')
    ax.set_title('Loss over cycles')
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Effective neuron count
    ax = axes[0, 1]
    ax.plot(list(cycles), history['effective_pre'], 'b-o', markersize=3, label='pre-merge')
    ax.plot(list(cycles), history['effective_post'], 'r--s', markersize=3, label='post-merge')
    ax.axhline(theoretical_min, color='k', ls='--', alpha=0.5,
               label=f'theoretical min ({theoretical_min})')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Effective neurons')
    ax.set_title(f'Effective neuron count (target: {n_teeth}-tooth sawtooth)')
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Neurons freed per cycle
    ax = axes[1, 0]
    ax.bar(list(cycles), history['neurons_freed'], color='steelblue', alpha=0.7, label='freed')
    ax.bar(list(cycles), history['n_clusters'], color='coral', alpha=0.5, label='clusters')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Count')
    ax.set_title('Clusters found / neurons freed per cycle')
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Final reconstruction
    ax = axes[1, 1]
    x_eval = history['x_eval']
    y_eval = history['y_eval']
    pred = history['predictions'][-1]
    final_mse = history['loss_post'][-1]
    final_eff = history['effective_post'][-1]

    ax.plot(x_eval, y_eval, 'k', lw=0.8, label='target')
    ax.plot(x_eval, pred, 'r', lw=1.2, label='prediction')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Final: MSE={final_mse:.2e}, effective neurons={final_eff} '
                 f'(min={theoretical_min})')
    ax.legend()
    ax.set_ylim(-0.15, 1.15)
    ax.grid(alpha=0.3)

    fig.suptitle(f'Iterative pruning: width={cfg.width}, {n_teeth}-tooth sawtooth, '
                 f'{len(history["loss_pre"])} cycles', fontsize=13)
    plt.tight_layout()
    path = f'{cfg.output_dir}/iterative_pruning_w{cfg.width}.png'
    plt.savefig(path, dpi=130)
    print(f"Saved {path}")
    plt.close()


if __name__ == "__main__":
    cfg = Config()
    history = run_experiment(cfg)
    plot_results(history, cfg)

    final_eff = history['effective_post'][-1]
    theoretical = 2 * cfg.n_folds
    print(f"\nFinal effective neurons: {final_eff}")
    print(f"Theoretical minimum: {theoretical}")
    print(f"Final MSE: {history['loss_post'][-1]:.2e}")
