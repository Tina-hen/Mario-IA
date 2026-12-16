from pathlib import Path
import pandas as pd
import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path("graficas")
OUTPUT.mkdir(exist_ok=True)

SEEDS = [42, 123, 456]
BATCHES = [32, 64, 96, 128, 256]
GAMMAS = [0.95, 0.98, 0.99, 0.993, 0.995]

base = yaml.safe_load(
    Path("configs/double_dqn_comparacion_42.yaml").read_text()
)

excluded = {"seed", "batch_size", "gamma"}

def common_config(cfg):
    return {
        k: v for k, v in cfg.items()
        if k not in excluded
    }

expected = {
    (seed, batch, 0.99)
    for seed in SEEDS
    for batch in BATCHES
} | {
    (seed, 128, gamma)
    for seed in SEEDS
    for gamma in GAMMAS
}

runs = {}

# Buscar experimentos comparables
for folder in sorted(Path("results").glob("double_dqn_seed*")):

    config = folder / "config.yaml"
    validation = folder / "validation.csv"

    if not config.exists() or not validation.exists():
        continue

    cfg = yaml.safe_load(config.read_text())

    key = (
        cfg.get("seed"),
        cfg.get("batch_size"),
        cfg.get("gamma")
    )

    if key not in expected:
        continue

    if common_config(cfg) != common_config(base):
        continue

    try:
        df = pd.read_csv(validation)
    except (ValueError, OSError):
        continue

    if df.empty:
        continue

    step_col = next(
        (c for c in ["step", "total_steps", "global_step"]
         if c in df.columns),
        None
    )

    if step_col is None:
        print("Columna de pasos desconocida:", folder.name)
        continue

    df[step_col] = pd.to_numeric(
        df[step_col], errors="coerce"
    )

    final_rows = df[df[step_col] == 100000]

    if final_rows.empty:
        continue

    final = final_rows.iloc[-1]

    best = df.sort_values(
        ["success_rate", "mean_distance", "mean_reward"],
        ascending=False
    ).iloc[0]

    if key in runs:
        print("Duplicado omitido:", folder.name)
        continue

    runs[key] = {
        "Semilla": key[0],
        "Batch": key[1],
        "Gamma": key[2],
        "Experimento": folder.name,
        "Mejor paso": best[step_col],
        "Mejor retorno": best["mean_reward"],
        "Mejor distancia": best["mean_distance"],
        "Mejor exito": best["success_rate"],
        "Retorno final": final["mean_reward"],
        "Distancia final": final["mean_distance"],
        "Exito final": final["success_rate"]
    }

print("\n=== COMPROBACION DE EXPERIMENTOS ===")
print(f"Completados: {len(runs)}/{len(expected)}")

missing = expected - set(runs)

if missing:
    print("\nExperimentos pendientes o no comparables:")

    for seed, batch, gamma in sorted(missing):
        print(f"Seed={seed}, Batch={batch}, Gamma={gamma}")

    raise SystemExit(
        "No se genera el resumen definitivo hasta completar el barrido."
    )

data = pd.DataFrame(list(runs.values()))

data.to_csv(
    OUTPUT / "barridos_3_semillas_completo.csv",
    index=False
)

metrics = [
    "Mejor retorno",
    "Mejor distancia",
    "Mejor exito",
    "Retorno final",
    "Distancia final",
    "Exito final"
]

def analyze(subset, parameter, name):

    subset = subset.sort_values([parameter, "Semilla"])

    subset.to_csv(
        OUTPUT / f"{name}_datos.csv",
        index=False
    )

    summary = subset.groupby(parameter)[metrics].agg(
        ["mean", "std", "count"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary.to_csv(
        OUTPUT / f"{name}_estadistica.csv"
    )

    print(f"\n=== BARRIDO DE {parameter.upper()} ===")
    print(summary.round(2).to_string())

    for metric, suffix in [
        ("Retorno final", "retorno_final"),
        ("Distancia final", "distancia_final"),
        ("Exito final", "exito_final"),
        ("Mejor retorno", "retorno_checkpoint")
    ]:

        grouped = subset.groupby(parameter)[metric]

        means = grouped.mean()
        stds = grouped.std()

        x = np.arange(len(means))

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.errorbar(
            x,
            means.values,
            yerr=stds.values,
            fmt="o-",
            capsize=5,
            label="Media +/- DT (3 semillas)"
        )

        for seed in SEEDS:

            individual = (
                subset[subset["Semilla"] == seed]
                .set_index(parameter)[metric]
                .reindex(means.index)
            )

            ax.scatter(
                x,
                individual.values,
                alpha=0.65,
                label=f"Semilla {seed}"
            )

        ax.set_xticks(x)
        ax.set_xticklabels(means.index)
        ax.set_xlabel(parameter)
        ax.set_ylabel(metric)
        ax.set_title(f"Double DQN: influencia de {parameter}")
        ax.grid(alpha=0.25)
        ax.legend()

        if metric == "Exito final":
            ax.set_ylim(-5, 105)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"{name}_{suffix}.png",
            dpi=300
        )

        plt.close(fig)

    # Diferencias emparejadas respecto a la referencia
    reference = 128 if parameter == "Batch" else 0.99

    paired = subset.pivot(
        index="Semilla",
        columns=parameter,
        values="Retorno final"
    )

    differences = paired.subtract(
        paired[reference],
        axis=0
    )

    differences.to_csv(
        OUTPUT / f"{name}_diferencias_pareadas.csv"
    )

    print("\nDiferencias respecto a la referencia:")
    print(differences.to_string())

    print("\nDiferencias medias:")
    print(differences.mean().round(2).to_string())

analyze(
    data[data["Gamma"] == 0.99],
    "Batch",
    "batch_3_semillas"
)

analyze(
    data[data["Batch"] == 128],
    "Gamma",
    "gamma_3_semillas"
)

print("\nAnalisis terminado.")
print("Resultados y figuras guardados en graficas/")

