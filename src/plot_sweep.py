"""Plot sawtooth depth×width sweep from cached training results."""
import numpy as np, matplotlib.pyplot as plt
import torch

def exact_sawtooth(x, n):
    y = x
    for _ in range(n):
        y = 2.0 * torch.relu(y) - 4.0 * torch.relu(y - 0.5)
    return y

N = 4
x_plot = torch.linspace(0, 1, 2000).unsqueeze(1)
y_tgt  = exact_sawtooth(x_plot, N).numpy()
x_np   = x_plot.numpy()

depths  = [2, 4, 8]
widths  = [4, 16, 32, 64, 128]

z = np.load("/home/claude/sawtooth_cache.npz")
grid_mse   = np.zeros((len(depths), len(widths)))
grid_neurs = np.zeros((len(depths), len(widths)), dtype=int)
grid_preds = {}
for i, d in enumerate(depths):
    for j, w in enumerate(widths):
        grid_mse[i, j]   = z[f"mse_{d}_{w}"][0]
        grid_neurs[i, j] = d * w
        grid_preds[(d, w)] = z[f"p_{d}_{w}"]

# ===== Figure 1: heatmap + scaling curve =====
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5),
                               gridspec_kw={"width_ratios": [1, 1.3]})

im = axA.imshow(grid_mse, origin="lower", cmap="viridis_r",
                norm=plt.matplotlib.colors.LogNorm(vmin=1e-5, vmax=1e-1))
axA.set_xticks(range(len(widths)));  axA.set_xticklabels(widths)
axA.set_yticks(range(len(depths))); axA.set_yticklabels(depths)
axA.set_xlabel("width"); axA.set_ylabel("depth")
axA.set_title("Final MSE on 16-tooth sawtooth\n(construction: 8 neurons, MSE = 0)")
for i in range(len(depths)):
    for j in range(len(widths)):
        axA.text(j, i, f"{grid_mse[i,j]:.1e}\n({grid_neurs[i,j]}n)",
                 ha="center", va="center",
                 color="white" if grid_mse[i,j] > 3e-3 else "black",
                 fontsize=8)
plt.colorbar(im, ax=axA, label="MSE (log)")

colors = plt.cm.plasma(np.linspace(0.1, 0.8, len(depths)))
for i, d in enumerate(depths):
    axB.plot(grid_neurs[i], grid_mse[i], "o-", color=colors[i],
             label=f"depth {d}", lw=1.5, markersize=6)
axB.axvline(2*N, color="k", ls="--", alpha=0.4,
            label=f"construction ({2*N} neurons)")
axB.set_xscale("log"); axB.set_yscale("log")
axB.set_xlabel("total neurons"); axB.set_ylabel("final MSE")
axB.set_title("MSE vs neuron count\npartial learning at width 32, solved only at width 128")
axB.legend(fontsize=9); axB.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/sawtooth_depth_sweep.png", dpi=130)
print("saved sawtooth_depth_sweep.png")

# ===== Figure 2: reconstruction grid =====
fig2, axes = plt.subplots(len(depths), len(widths),
                          figsize=(3.2 * len(widths), 2.2 * len(depths)),
                          sharex=True, sharey=True)
for i, d in enumerate(depths):
    for j, w in enumerate(widths):
        ax = axes[i, j]
        ax.plot(x_np, y_tgt, "k", lw=0.6, alpha=0.4, label="target")
        ax.plot(x_np, grid_preds[(d, w)], "tab:red", lw=1.1, label="trained")
        ax.set_ylim(-0.15, 1.15)
        solved = "✓" if grid_mse[i, j] < 1e-3 else ""
        ax.set_title(f"d={d}, w={w}  ({d*w} neurons) {solved}\nMSE={grid_mse[i,j]:.1e}",
                     fontsize=9)
        if i == len(depths) - 1: ax.set_xlabel("x")
        if j == 0: ax.set_ylabel(f"depth {d}", fontsize=10)

fig2.suptitle("Reconstructions across depth × width  "
              "(target: 16-tooth sawtooth in black, trained net in red)",
              y=1.00, fontsize=12)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/sawtooth_reconstructions.png", dpi=130)
print("saved sawtooth_reconstructions.png")

print("\n================ SUMMARY ================")
print(f"Target: {2**N} teeth. Exact construction: {2*N} neurons, MSE = 0.")
best_idx = np.unravel_index(grid_mse.argmin(), grid_mse.shape)
print(f"Best trained: depth {depths[best_idx[0]]}, width {widths[best_idx[1]]}, "
      f"{grid_neurs[best_idx]} neurons "
      f"({grid_neurs[best_idx]//(2*N)}× construction), "
      f"MSE = {grid_mse[best_idx]:.2e}")
