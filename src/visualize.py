import matplotlib.pyplot as plt
from train import run_training


def plot_loss_curve(model, save_path):
    plt.figure(figsize=(6, 4))
    plt.plot(model.loss_history, color="#2563eb")
    plt.xlabel("Iteration")
    plt.ylabel("Training Loss (MSE)")
    plt.title("Gradient Descent Convergence")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_predictions(y_test, y_pred_test, save_path):
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, y_pred_test, alpha=0.6, color="#16a34a", edgecolor="k", linewidth=0.3)

 
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect prediction")

    plt.xlabel("Actual y")
    plt.ylabel("Predicted y")
    plt.title("Predicted vs Actual (Test Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    results = run_training()

    plot_loss_curve(results["model"], "../results/loss_curve.png")
    plot_predictions(results["y_test"], results["y_pred_test"], "../results/predictions_vs_actual.png")

    print("Plots saved to results/")
