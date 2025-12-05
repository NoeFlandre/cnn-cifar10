import matplotlib.pyplot as plt
import pandas as pd

try:
    train_df = pd.read_csv("train_metrics.csv")
    test_df = pd.read_csv("test_metrics.csv")

except FileNotFoundError:
    print(f"CSV do not exist")

epochs = range(1, len(train_df)+1)

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(epochs, train_df["Train Loss"], color="red", label="Train Loss")
plt.plot(epochs, test_df["Test Loss"], color="orange", label="Test Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Train and test losses vs epochs")
plt.legend()
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(epochs, train_df["Train Accuracy"], color="blue", label="Train Accuracy")
plt.plot(epochs, test_df["Test Accuracy"], color="cyan", label="Test Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Train and test accuracies vs epochs")
plt.legend()
plt.grid(True)

plt.savefig("results.png", dpi=300)
plt.close