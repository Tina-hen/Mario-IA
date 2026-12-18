# Aprendizaje por refuerzo profundo aplicado a Super Mario Bros

**Autora:** Tina Inés Rodríguez Hernandez

## Objetivo

Desarrollar y comparar dos algoritmos de aprendizaje por
refuerzo profundo, DQN y Double DQN, aplicados al videojuego
Super Mario Bros.

El entrenamiento principal se realiza en el nivel 1-1 y se estudia
la capacidad de generalización en los niveles 1-2, 1-3 y 1-4.

También como extensión, se hace un experimento de aprendizaje multinivel
en los escenarios 1-1 y 2-1.

## Algoritmos implementados

- Agente aleatorio (baseline).
- Deep Q-Network (DQN).
- Double Deep Q-Network (Double DQN).
- Double DQN mejorado mediante aprendizaje multistep,
  ajustes de recompensa y entrenamiento adicional.

Los algoritmos se implementan utilizando PyTorch.

## Entorno

https://github.com/Kautenja/gym-super-mario-bros

## Instalación

```bash
git clone https://github.com/Tina-hen/Mario-IA.git
cd Mario-IA

python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Entrenamiento

### Agente aleatorio

```bash
python baseline.py
```

### DQN

```bash
python train.py --config configs/dqn_comparacion_42.yaml
```

### Double DQN

```bash
python train.py --config configs/double_dqn_comparacion_42.yaml
```

### Comparación con tres semillas

```bash
for SEED in 42 123 456; do
    python train.py --config configs/dqn_comparacion_${SEED}.yaml
    python train.py --config configs/double_dqn_comparacion_${SEED}.yaml
done
```

## Evaluación del modelo ganador

```bash
python evaluate.py --model models/ganador/mario_ganador.pt --level 1-1 --episodes 30
```

## Visualización en directo

```bash
python -u live_mario.py --model models/ganador/mario_ganador.pt --level 1-1
```

Abrir http://localhost:5000 en el navegador.
En una conexión SSH será necesario redirigir el puerto 5000.

## Resultados
### Comparación controlada

Resultados finales tras 100.000 decisiones de entrenamiento
por ejecución, utilizando tres semillas:

| Agente | Retorno medio | Distancia media | Éxito |
|---|---:|---:|---:|
| Aleatorio | 578.66 | 696.30 | 0% |
| DQN | 212.33 | 405.67 | 0% |
| Double DQN | 486.00 | 814.33 | 0% |

### Double DQN mejorado

El Double DQN mejorado consigue completar el nivel 1-1
en las 30 evaluaciones realizadas.

| Nivel | Retorno medio | Distancia media | Éxito |
|---|---:|---:|---:|
| 1-1 | 3074 | 3161 | 100% |
| 1-2 | 122 | 184 | 0% |
| 1-3 | 246 | 309 | 0% |
| 1-4 | 171 | 233 | 0% |

Los resultados muestran un aprendizaje satisfactorio
en el escenario de entrenamiento, pero una capacidad
de generalización limitada.

## Experimentos

- Comparación entre DQN y Double DQN con tres semillas.
- Barrido de batch size: 32, 64, 96, 128 y 256.
- Barrido de gamma: 0.95, 0.98, 0.99, 0.993 y 0.995.
- Análisis de eficiencia de muestras.
- Análisis del coste computacional.
- Evaluación en niveles no vistos durante el entrenamiento.

El modelo ganador procede de un proceso adicional de
entrenamiento y ajuste de hiperparámetros. No tiene el
mismo presupuesto de entrenamiento que los experimentos
de comparación controlada.

## Experimento adicional: aprendizaje multinivel

Se entrena una única red Double DQN en los niveles 1-1 y 2-1,
partiendo del modelo ganador original y utilizando una memoria
de experiencias compartida.

```bash
python -u train_multinivel.py
```

### Evaluación del modelo multinivel seleccionado

```bash
MODEL=models/multinivel_1797484988770161404/best_model.pt

for LEVEL in 1-1 2-1; do
    python evaluate.py --model "$MODEL" --level "$LEVEL" --episodes 30
done
```

| Nivel | Retorno medio | Distancia media | Éxito |
|---|---:|---:|---:|
| 1-1 | 3093 | 3161 | 100% |
| 2-1 | 2202 | 2282 | 0% |

El modelo conserva la capacidad de completar el nivel 1-1 y
mejora considerablemente su rendimiento en el nivel 2-1,
aunque todavía no consigue completarlo.

Este experimento es independiente de la comparación controlada
y de la evaluación de generalización.

## Estructura del proyecto

- agents/: implementación de los agentes y redes neuronales.
- environment/: entorno y preprocesamiento.
- configs/: configuraciones de los experimentos.
- models/: modelos entrenados.
- results/: resultados experimentales.
- graficas/: figuras y tablas.
- train.py: entrenamiento.
- evaluate.py: evaluación.
- validation.py: validación.
- baseline.py: agente aleatorio.
- live_mario.py: visualización en directo.
- train_multinivel.py: entrenamiento conjunto en varios niveles.
- analizar_aprendizaje.py: análisis de las curvas de aprendizaje,
  eficiencia de muestras y coste computacional.
- analizar_barridos.py: análisis de sensibilidad de hiperparámetros
  y generación de resultados estadísticos para las tres semillas.
  
## Hardware y software

- NVIDIA GeForce RTX 5070 Ti.
- 30 GiB de memoria RAM disponible en el sistema.
- Python 3.13.18.
- PyTorch 2.15.0.
- Linux.