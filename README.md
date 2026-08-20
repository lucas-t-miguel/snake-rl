# Aprendizaje por Refuerzo aplicado al juego Snake

Implementación y comparativa de distintos algoritmos de aprendizaje por refuerzo (Monte Carlo, Q-Learning, DQN y variantes) sobre un entorno personalizado del juego Snake, construido desde cero con la API de Gymnasium.

## Descripción del problema

El juego Snake es un problema clásico de toma de decisiones secuenciales con horizonte largo: la serpiente debe maximizar su longitud comiendo comida sin chocarse consigo misma ni con las paredes. En este proyecto se construye un entorno propio que añade complejidad al problema estándar (obstáculos que se mueven y comida peligrosa) y se evalúan distintos algoritmos de RL sobre él, desde métodos tabulares hasta redes neuronales profundas.

## Objetivo

- Diseñar e implementar un entorno de Gymnasium personalizado con mecánicas adicionales sobre el Snake estándar.
- Comparar el rendimiento de distintos algoritmos de aprendizaje por refuerzo: Monte Carlo, Q-Learning y Deep Q-Learning con sus variantes.
- Analizar el impacto de los hiperparámetros (tasa de aprendizaje, factor de descuento, decaimiento de epsilon) en la convergencia de cada algoritmo.
- Evaluar el efecto de las mejoras Double DQN y Dueling DQN sobre el DQN estándar.

## Entorno personalizado: SnakeEnv

El entorno está implementado como una clase de Gymnasium (`gym.Env`) con las siguientes características propias respecto a un Snake estándar:

- **Obstáculos dinámicos:** 3 obstáculos que se mueven a celdas adyacentes libres cada N pasos, aumentando la dificultad a medida que la serpiente crece.
- **Comida mala:** además de la comida buena (recompensa positiva), existe una comida mala que termina el episodio con penalización si la serpiente la come.
- **Espacio de observación diseñado a mano** (vector de 14 variables binarias/continuas):
  - Peligro relativo en las tres direcciones (frente, izquierda, derecha)
  - Dirección actual en codificación one-hot (4 variables)
  - Posición relativa de la comida buena (4 variables)
  - Comida mala justo delante (1 variable)
  - Obstáculo justo delante (1 variable)
  - Longitud normalizada de la serpiente (1 variable, continua → discretizada para métodos tabulares)
- **Reward shaping explícito:** penalización por paso (-0.01), recompensa por acercarse a la comida buena (±0.1), penalización alta por colisión o comida mala (-20), recompensa por comer (+10).
- **Modos de ejecución:** agente aleatorio, control manual por teclado, o agente entrenado. Visualización con Pygame.

## Algoritmos implementados

### 1. Agente Aleatorio
Baseline de referencia. Elige acciones uniformemente al azar, sin aprendizaje. Sirve para establecer el nivel mínimo de rendimiento que cualquier agente entrenado debe superar.

### 2. Monte Carlo Control
Método tabular que aprende actualizando la tabla Q al final de cada episodio completo, usando los retornos reales acumulados. Se probaron 5 valores de ε (0.2, 0.1, 0.05, 0.01, 0) con entrenamiento paralelo mediante `joblib` para aprovechar todos los núcleos del procesador. Se entrenaron 500.000 episodios por configuración.

### 3. Q-Learning
Método tabular con diferencias temporales (TD). A diferencia de Monte Carlo, actualiza la tabla Q paso a paso sin esperar al final del episodio. Implementado con una clase propia (`AgenteQLearning`) con decaimiento multiplicativo de ε por episodio, seguimiento de métricas de entrenamiento (recompensa, longitud, estados explorados, epsilon) y logging periódico.

### 4. DQN (Deep Q-Network)
Sustitución de la tabla Q por una red neuronal (PyTorch), lo que permite generalizar a estados no vistos. Implementado con:
- **Replay buffer** para romper la correlación entre transiciones consecutivas
- **Target network** actualizada periódicamente para estabilizar el objetivo TD
- Política ε-greedy con decaimiento

### 5. Double DQN + Dueling DQN
Dos mejoras sobre el DQN estándar, combinadas en un único agente mejorado:
- **Double DQN:** separa la selección de la acción (policy net) de su evaluación (target net), eliminando el sesgo de sobreestimación del DQN estándar.
- **Dueling DQN:** descompone el valor Q en dos cabezas de la red — función de valor V(s) y función de ventaja A(s,a) — permitiendo aprender el valor de los estados de forma más eficiente, especialmente útil en situaciones donde la acción concreta importa poco.

El notebook incluye una gráfica comparativa directa de recompensa y longitud media entre DQN estándar y Double+Dueling DQN a lo largo de 3.000 episodios.

## Resultados

Los algoritmos se comparan en dos ejes principales: recompensa total por episodio (media móvil) y longitud media de la serpiente al finalizar el episodio.

**Monte Carlo:** se visualizan las curvas de aprendizaje de los 5 valores de ε para identificar el equilibrio exploración-explotación óptimo.

**Q-Learning:** se incluyen curvas de recompensa, longitud y decaimiento de ε a lo largo de 20.000 episodios.

**DQN vs Double+Dueling DQN:** gráfica comparativa directa de recompensa y longitud media, mostrando si las mejoras arquitectónicas producen beneficio real sobre el entorno diseñado.

## Tecnologías usadas

- **Lenguaje:** Python 3.12
- **Entorno personalizado:** Gymnasium
- **Visualización del juego:** Pygame
- **Métodos tabulares:** NumPy, collections.defaultdict
- **Deep Learning:** PyTorch
- **Paralelización:** joblib
- **Análisis y visualización:** pandas, matplotlib
- **Notebooks:** Jupyter

## Estructura del repositorio

```
snake-rl/
├── snake.py                       Entorno personalizado de Gymnasium (SnakeEnv)
├── reinforcement_learning.ipynb   Implementación y comparativa de algoritmos
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

```bash
# 1. Clonar el repositorio
git clone https://github.com/lucas-t-miguel/snake-rl.git
cd snake-rl

# 2. Crear entorno virtual e instalar dependencias
python -m venv venv
venv\Scripts\activate     # En Windows
source venv/bin/activate  # En Linux/Mac
pip install -r requirements.txt

# 3. Ejecutar el notebook
jupyter notebook reinforcement_learning.ipynb
```

## Mejoras futuras

- Implementar Prioritized Experience Replay para muestrear las transiciones más informativas del replay buffer con mayor frecuencia.
- Explorar algoritmos de política (PPO, A2C) como alternativa a los métodos basados en valor Q.
- Aumentar el tamaño del grid y la complejidad del entorno para evaluar la escalabilidad de cada algoritmo.
- Implementar un curriculum de dificultad progresiva (empezar sin obstáculos y aumentar gradualmente).

---
Lucas T. Miguel · [GitHub](https://github.com/lucas-t-miguel)
