import matplotlib.pyplot as plt
from pathlib import Path

def duo_line_graph(
    x_range,
    train_losses,
    val_losses,
    title="loss curve",
    xlabel="epoch",
    ylabel="loss",
    save_path=None,
):
    x_vals = list(x_range)
    plt.figure(figsize=(8, 4.5))
    
    plt.plot(
        x_vals, train_losses, color="tab:blue", linewidth=2,
        marker="o", markersize=5, label="training loss"
    )
    plt.plot(
        x_vals, val_losses, color="tab:orange", linewidth=2,
        marker="o", markersize=5, label="validation loss"
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="best")
    
    plt.tight_layout()
    if save_path is not None:
        folder = Path("plots")
        folder.mkdir(exist_ok=True)
        plt.savefig(folder / save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plt_confusion_matrix(
    label,
    pred,
    title="Test Confusion Matrix",
    labels=["pizza", "not pizza"],
    save_path=None,
):
    # lazy import 
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    cm = confusion_matrix(label, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

    ax.set_title(title)
    plt.tight_layout()
    if save_path is not None:
        folder = Path("plots")
        folder.mkdir(exist_ok=True)
        plt.savefig(folder / save_path, dpi=300, bbox_inches="tight")
    plt.show()