import matplotlib.pyplot as plt

# ---- Manually insert your recorded values ----
train_losses = [7.0557, 6.3801, 6.1860, 6.0254, 5.8872,
                5.7605, 5.6466, 5.5386, 5.4396, 5.3447]

val_losses = [6.5043, 6.3082, 6.1648, 6.0438, 5.9528,
              5.8701, 5.8023, 5.7440, 5.6949, 5.6510]

perplexities = [667.98, 549.07, 475.73, 421.51, 384.84,
                354.28, 331.05, 312.30, 297.35, 284.59]

num_epochs = len(train_losses)
epochs = range(1, num_epochs + 1)

plt.figure(figsize=(12, 5))

# Loss Curves
plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, label='Train Loss')
plt.plot(epochs, val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()

# Perplexity Curve
plt.subplot(1, 2, 2)
plt.plot(epochs, perplexities, label='Perplexity')
plt.xlabel('Epoch')
plt.ylabel('Perplexity')
plt.title('Validation Perplexity')
plt.legend()

plt.tight_layout()

# Save figure for report
plt.savefig("training_curves.png", dpi=300)

plt.show()