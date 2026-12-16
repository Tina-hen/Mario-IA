from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("graficas")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(
    OUT / "evaluacion_final_semillas.csv"
)

baseline = pd.read_csv(
    "results/random_baseline.csv"
)

winner_file = sorted(
    Path("results/ganador").glob("evaluation_1-1_*.csv")
)[-1]

winner = pd.read_csv(winner_file)

agents = ["Aleatorio", "DQN", "Double DQN", "DDQN optimizado"]

metrics = [
    ("Retorno", "reward", "Retorno medio", "retorno"),
    ("Distancia", "max_x", "Distancia media", "distancia"),
    ("Exito (%)", "success", "Tasa de éxito (%)", "exito")
]

for metric, column, ylabel, name in metrics:

    factor = 100 if column == "success" else 1

    values = [
        baseline[column] * factor,
        df.loc[df["Algoritmo"] == "dqn", metric],
        df.loc[df["Algoritmo"] == "double_dqn", metric],
        winner[column] * factor
    ]

    means = [v.mean() for v in values]
    stds = [v.std(ddof=1) for v in values]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        agents,
        means,
        yerr=stds,
        capsize=6,
        color=["gray", "steelblue", "seagreen", "darkorange"],
        alpha=0.85
    )

    for i in [1, 2]:

        ax.scatter(
            i + np.linspace(-0.15, 0.15, len(values[i])),
            values[i],
            color="black",
            s=25,
            zorder=4
        )

    for i, bar in enumerate(bars):

        ax.annotate(
            f"{means[i]:.2f}",
            xy=(bar.get_x() + bar.get_width()/2,
                means[i] + stds[i]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=10
        )

    ax.set_ylabel(ylabel)
    ax.set_title(f"Evaluación final: {ylabel}")
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.18)

    if column == "success":
        ax.set_ylim(0, 115)

    fig.text(
        0.5, 0.025,
        "Media ± DT entre semillas (DQN y DDQN) "
        "o entre episodios (aleatorio y optimizado).\n"
        "El modelo optimizado utiliza un presupuesto "
        "de entrenamiento diferente.",
        ha="center",
        fontsize=8
    )

    fig.tight_layout(rect=[0, 0.10, 1, 1])

    fig.savefig(
        OUT / f"evaluacion_final_{name}.png",
        dpi=300
    )

    plt.close(fig)

    print("Generada:", name)

print("Todas las gráficas guardadas correctamente.")

