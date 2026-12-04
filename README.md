# Control IA Robot Delta: Reorganización de Peones con Q-Learning y Visión por Computadora (CNN)

Ronald Andrés Gutiérrez Navarro

Este proyecto implementa un sistema inteligente de control y reorganización autónoma de piezas para un **Robot Delta mecatrónico**. Combina visión por computadora basada en Redes Neuronales Convolucionales (CNN), Aprendizaje por Refuerzo tabular (Q-Learning) y comunicación serial de bajo nivel con microcontroladores Arduino.

---

## Tabla de Contenidos

1. [Descripción General](#descripción-general)
2. [Arquitectura del Sistema](#arquitectura-del-sistema)
3. [Modelo de Aprendizaje por Refuerzo (Q-Learning)](#modelo-de-aprendizaje-por-refuerzo-q-learning)
4. [Estructura del Proyecto](#estructura-del-proyecto)
5. [Requisitos del Sistema e Instalación](#requisitos-del-sistema-e-instalación)
6. [Guía de Uso y Ejecución](#guía-de-uso-y-ejecución)
7. [Protocolo de Comunicación Hardware (Arduino)](#protocolo-de-comunicación-hardware-arduino)
8. [Resultados de Desempeño](#resultados-de-desempeño)

---

##  Descripción General

El objetivo del sistema es reorganizar cuatro posiciones fijas (`P1`, `P2`, `P3`, `P4`) ocupadas por **tres peones (dos blancos y uno rojo)** y **un espacio VACÍO** que actúa como espacio auxiliar de maniobra.

El flujo continuo del sistema se compone de cuatro fases:
1. **Percepción Visual**: Captura del estado mediante una cámara Logitech HD (1280x720) y clasificación de regiones de interés (ROIs) mediante una CNN.
2. **Toma de Decisiones (IA)**: Consulta a una política Q-Learning tabular entrenada para determinar la secuencia de movimientos óptima hacia el estado objetivo.
3. **Planificación de Trayectoria**: Lectura y concatenación de archivos de trayectoria (`.txt`) con los puntos interpolados de cada movimiento.
4. **Ejecución Física**: Envío secuencial del plan de puntos y comandos de inicio (`e1`) a la tarjeta Arduino mediante puerto serie COM.

---

##  Modelo de Aprendizaje por Refuerzo (Q-Learning)

### Espacio de Estados (S)
- **Configuración de posiciones**: `(P1, P2, P3, P4)`.
- **Clases válidas**: `BLANCO`, `ROJO`, `VACIO`.
- **Inventario constante**: 2 peones `BLANCO`, 1 peón `ROJO`, 1 espacio `VACIO`.
- **Total de estados válidos**: 12 estados permutables.
- **Estado Objetivo (S3)**: `("BLANCO", "ROJO", "BLANCO", "VACIO")`.

### Espacio de Acciones (A)
- **Movimientos dirigidos**: Movimiento de un peón desde una posición ocupada hacia la posición `VACIO`.
- **Total de acciones posibles**: 12 pares dirigidos `(origen, destino)` con índices de 0 a 3.

### Función de Recompensa (R) y Actualización Q
- **Recompensa por paso**: `-1.0` (penalización por movimiento intermedio).
- **Recompensa final**: `+100.0` al alcanzar el estado objetivo.
- **Ecuación de Bellman Tabular**:
  `Q(s, a) = Q(s, a) + alpha * [r + gamma * max Q(s', a') - Q(s, a)]`

### Hiperparámetros de Entrenamiento
- **Episodios**: 15,000
- **Tasa de aprendizaje (alpha)**: 0.15
- **Factor de descuento (gamma)**: 0.95
- **Exploración (epsilon)**: 1.0 -> 0.03 (decay = 0.9995)
- **Límite de pasos por episodio**: 30

---

## Estructura del Proyecto

```text
Control_IA_Robot_Delta/
├── aprendizaje_refuerzo/
│   ├── entorno_delta.py           # Entorno discreto simulación Delta (Gym-like)
│   ├── agente_qlearning.py         # Entrenamiento del agente Q-Learning
│   ├── evaluar_politica.py        # Evaluación offline de la Q-table aprendida
│   ├── integrar_cnn_qlearning.py  # Módulo de integración Cámara + CNN + Q-Learning
│   └── ejecutar_qlearning_delta.py # Ejecutor del plan completo y control serial
├── vision/
│   └── detector.py                # Clasificación de imágenes y cálculo de ROIs con CNN
├── robot/
│   └── comunicacion_robot.py      # Gestión del puerto serie COM, codificación e1 y TXT
├── resultados/
│   ├── q_table_delta.npz          # Matriz Q(s,a) comprimida guardada
│   └── historial_qlearning.csv    # Registro de recompensa, pasos y epsilon por episodio
├── figuras/                       # Esquemas y gráficos de trayectorias
├── requirements.txt               # Dependencias de librerías Python
└── README.md                      # Documentación detallada del proyecto
```

---

##  Requisitos del Sistema e Instalación

### Requisitos Hardware
- Robot Delta impulsado por servomotores / motores paso a paso.
- Tarjeta de control Arduino conectada mediante puerto Serie/USB (COM11 a 115200 baudios).
- Cámara web USB (Logitech o equivalente) calibrada sobre las 4 posiciones.

### Instalación de Dependencias

1. Entorno de desarrollo recomendado (Python 3.10+).
2. Instalación de paquetes necesarios:
   ```bash
   pip install -r requirements.txt
   ```

---

##  Guía de Uso y Ejecución

### 1. Entrenar el Agente Q-Learning
Genera la tabla de valores Q óptimos y guarda el archivo `resultados/q_table_delta.npz`:
```bash
python aprendizaje_refuerzo/agente_qlearning.py
```

### 2. Evaluar la Política Aprendida
Comprueba de forma determinista la tasa de éxito y la longitud óptima desde las 12 configuraciones posibles:
```bash
python aprendizaje_refuerzo/evaluar_politica.py
```

### 3. Verificación Lógica de la CNN y Q-Table (Sin Cámara)
Valida la coherencia entre el modelo de visión y la política sin abrir dispositivos de video:
```bash
python aprendizaje_refuerzo/integrar_cnn_qlearning.py --verificar
```

### 4. Simulación Visual con Cámara (Sin Movimiento del Robot)
Despliega la interfaz gráfica en tiempo real clasificando los peones y sugiriendo la mejor acción Q:
```bash
python aprendizaje_refuerzo/integrar_cnn_qlearning.py
```

### 5. Previsualización del Plan Completo
Calcula la secuencia de movimientos concatenada desde la detección visual en vivo sin conectar el puerto COM:
```bash
python aprendizaje_refuerzo/ejecutar_qlearning_delta.py
```

### 6. Ejecución Física del Robot
Habilita la carga de puntos al Arduino y el envío de comandos tras confirmación explícita del usuario:
```bash
python aprendizaje_refuerzo/ejecutar_qlearning_delta.py --ejecutar
```

---

## Protocolo de Comunicación Hardware (Arduino)

- **Puerto Serie por Defecto**: `COM11`
- **Velocidad**: `115200 Baudios`
- **Paquete por Punto**: 9 bytes codificados con coordenadas espaciales.
- **Límite de Memoria RAM Arduino**: Encriptación y buffers adaptados a `MAX_PUNTOS`.
- **Handshake de Seguridad**:
  - Comando `COMMAND_SET_PROGRAM_ARRAY` inicia la carga de matriz.
  - El microcontrolador responde con `##` (byte `0x06`) confirmando cada punto recibido.
  - El comando ASCII `e1` dispara la ejecución física única del plan.

---

## Resultados de Desempeño

- **Tasa de Éxito**: **100%** en la resolución de las 12 configuraciones iniciales.
- **Optimalidad**: **100%** de las rutas encontradas corresponden a la distancia mínima de movimientos calculada por Búsqueda en Anchura (BFS).
- **Estabilidad**: Convergencia rápida antes del episodio 15,000 manteniendo un factor epsilon_min = 0.03.
