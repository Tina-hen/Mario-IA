from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("graficas")
OUT.mkdir(exist_ok=True)

BLOCK = 5000
BUDGET = 100000

experiments = pd.read_csv(
    OUT / "comparacion_semillas.csv"
)

assert len(experiments) == 6

training_data = []
validation_data = []
costs = []

for _, row in experiments.iterrows():

    name = row["Experimento"]
    seed = int(row["Semilla"])

    algorithm = (
        "Double DQN"
        if name.startswith("double_dqn")
        else "DQN"
    )

    folder = Path("results") / name

    train = pd.read_csv(folder / "training.csv")
    val = pd.read_csv(folder / "validation.csv")

    assert val["total_steps"].max() == BUDGET

    train["Algoritmo"] = algorithm
    train["Semilla"] = seed

    train["Bloque"] = (
        (train["total_steps"] - 1) // BLOCK + 1
    ) * BLOCK

    blocks = train.groupby("Bloque")["reward"].mean()

    for step, reward in blocks.items():
        training_data.append({
            "Algoritmo": algorithm,
            "Semilla": seed,
            "Pasos": step,
            "Retorno": reward
        })

    val["Algoritmo"] = algorithm
    val["Semilla"] = seed

    validation_data.append(val)

    costs.append({
        "Algoritmo": algorithm,
        "Semilla": seed,
        "Experimento": name,
        "Episodios completados": len(train),
        "Ultimo paso registrado": train["total_steps"].max(),
        "Tiempo registrado (s)": (
            train["elapsed_seconds"].max()
            if "elapsed_seconds" in train.columns
            else np.nan
        )
    })

baseline = pd.read_csv(
    "results/random_baseline.csv"
)

baseline_mean = baseline["reward"].mean()
baseline_std = baseline["reward"].std()

def plot_curves(data, title, filename, ylabel):

    fig, ax = plt.subplots(figsize=(9, 5))

    for algorithm in ["DQN", "Double DQN"]:

        subset = data[
            data["Algoritmo"] == algorithm
        ]

        summary = subset.groupby("Pasos")["Retorno"].agg(
            ["mean", "std", "count"]
        )

        summary = summary[summary["count"] == 3]

        x = summary.index.to_numpy()
        mean = summary["mean"].to_numpy()
        std = summary["std"].to_numpy()

        line, = ax.plot(
            x, mean,
            label=f"{algorithm} (3 semillas)",
            linewidth=2
        )

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.15
        )

    ax.axhline(
        baseline_mean,
        color="gray",
        linestyle="--",
        linewidth=2,
        label="Aleatorio (media de 90 episodios)"
    )

    ax.set_xlabel("Pasos de interacción")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, BUDGET)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)

training = pd.DataFrame(training_data)

training.to_csv(
    OUT / "aprendizaje_conjunto_datos.csv",
    index=False
)

plot_curves(
    training,
    "Curvas de aprendizaje en Super Mario Bros",
    "aprendizaje_conjunto.png",
    "Retorno medio por episodio y bloque"
)

validation = pd.concat(
    validation_data,
    ignore_index=True
)

validation_plot = validation.rename(
    columns={
        "total_steps": "Pasos",
        "mean_reward": "Retorno"
    }
)

plot_curves(
    validation_plot,
    "Evolución del rendimiento en validación",
    "validacion_conjunta.png",
    "Retorno medio de evaluación"
)

costs = pd.DataFrame(costs)

costs.to_csv(
    OUT / "coste_computacional.csv",
    index=False
)

print("\n=== BASELINE ===")
print(f"Retorno medio: {baseline_mean:.2f}")
print(f"Desviacion tipica: {baseline_std:.2f}")

print("\n=== COSTE COMPUTACIONAL ===")
print(costs.to_string(index=False))

print("\n=== COSTE MEDIO POR ALGORITMO ===")

print(
    costs.groupby("Algoritmo")[
        "Tiempo registrado (s)"
    ].agg(["mean", "std"]).round(2)
)

print("\n=== EFICIENCIA DE MUESTRAS ===")

# Umbral retrospectivo: superar el retorno medio aleatorio
threshold = baseline_mean
efficiency = []

for (algorithm, seed), group in validation.groupby(
    ["Algoritmo", "Semilla"]
):

    group = group.sort_values("total_steps")

    reached = group[
        group["mean_reward"] >= threshold
    ]

    first_step = (
        reached.iloc[0]["total_steps"]
        if not reached.empty
        else np.nan
    )

    efficiency.append({
        "Algoritmo": algorithm,
        "Semilla": seed,
        "Umbral": threshold,
        "Alcanzado": not reached.empty,
        "Primer paso observado": first_step
    })

efficiency = pd.DataFrame(efficiency)

efficiency.to_csv(
    OUT / "eficiencia_muestras.csv",
    index=False
)

print(efficiency.to_string(index=False))

print("\nFiguras y tablas guardadas en graficas/")

