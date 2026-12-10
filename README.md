# EvacLab — Rayos X del metamodelo determinista de evacuación

**EvacLab** es un laboratorio interactivo en un único archivo de Python (Tkinter + OR-Tools) que ejecuta, **paso a paso y a la vista**, el metamodelo determinista de planificación de evacuaciones familiares ante huracanes del Capítulo II de la tesis doctoral de Yasmany Fernández-Fernández (Universidad de La Habana).

> *English summary:* EvacLab is a single-file Tkinter laboratory that X-rays, line by line and in real time, a two-phase deterministic evacuation model: an integer multicommodity family-flow model (P_I^D) followed by heterogeneous fleet scheduling (P_II^D) with Hierarchical Decomposition by Origin (DJO). It includes a complexity lab (scaling sweeps, effort thresholds, bin-packing reduction) and stores every step as JSON. The user interface is in English.

![Vista general](docs/img/main_annot.png)

## Qué hace

La herramienta reproduce la cadena de la Figura 2.2 de la tesis:

```
Demanda f0(h,i) ──Alg I──► I ──P_I^D──► x^F ──Alg II──► Ω ──Alg III──► {Ω_o} ──Alg IV (DJO) / monolítico──► P_II^D ──► posóptimo (2.20)
```

| Componente | Contenido |
|---|---|
| **Algoritmo I** | Identificadores familiares `id ≡ (h, i)` |
| **P_I^D** | Flujo multibien entero con activación de nodos (Ecs. 2.3–2.15) |
| **Algoritmos II y III** | Extracción de rutas familiares por cuello de botella y partición por origen |
| **P_II^D** | Programación de una flota heterogénea con consolidación (Ecs. 2.18–2.34) |
| **Algoritmo IV (DJO)** | Problema maestro (2.38–2.41) y subproblemas por origen; Lema 2.1, Teorema 2.1, Proposición 2.1 |
| **Posóptimo** | Política terminal ρ_v (Ecs. 2.20a–c) |

## Características

- **Rayos X en vivo:** la línea activa del pseudocódigo de la tesis y la línea real de Python, con un contador de ejecuciones por línea.
- **Red reticular animada:** flujo de familias, caminos y cuellos de botella del Algoritmo II, rutas y reproducción de la flota en el tiempo.
- **Radiografía del modelo:** familias de restricciones con sus filas y la matriz A (patrón de dispersión) construida en vivo.
- **Laboratorio de complejidad:**
  - Barridos de tamaño con ajustes exponencial y polinomial, umbral de esfuerzo n* y umbral logístico n₅₀.
  - Brecha de integralidad y superficie de sensibilidad 2-D.
  - Verificación numérica del Teorema 2.1 y la Proposición 2.1.
  - Reducción de empaquetamiento en contenedores (bin packing) dentro de P_II^D.
- **Datos:** cada paso se guarda en JSON (`trace.json`, `experiment.json`) y cada etapa en imágenes PNG.
- **Casos de la tesis:** Ejemplos 2.1, 2.2 (casos A y B) y 2.4, una red georreferenciada de La Habana y retículas aleatorias.

| Algoritmo II en vivo | Verificación del Teorema 2.1 |
|---|---|
| ![Alg II](docs/img/ex22B_alg2.png) | ![Teorema 2.1](docs/img/lab_theorem.png) |

## Instalación

Requisitos: Python 3.9 o superior. Tkinter viene incluido con Python.

```bash
pip install -r requirements.txt
```

## Ejecución

**Spyder (Anaconda, Windows), recomendado:**
1. Abra `Evac_Lab.py`.
2. En *Run ▸ Configuration per file*, marque *Execute in a dedicated console*.
3. Pulse **F5**.

**Terminal:**
```bash
python Evac_Lab.py
```

Atajos de teclado:

| Tecla | Acción |
|---|---|
| F5 | Ejecutar la cadena |
| Barra espaciadora | Pausar o reanudar |
| → | Avanzar un paso |
| Esc | Detener |
| Ctrl+S | Guardar la traza JSON |
| Ctrl+K | Configuración avanzada |

Los resultados se guardan en la carpeta `EvacLab_runs/`, junto al script.

## Documentación

La guía completa en español está en [`docs/Guia_Evac_Lab.pdf`](docs/Guia_Evac_Lab.pdf). Explica cada botón y la formulación matemática, y recorre ejemplos guiados con valores verificables a mano.

## Estructura del repositorio

```
EvacLab/
├── Evac_Lab.py            # laboratorio completo (un solo archivo)
├── requirements.txt
├── CITATION.cff
├── README.md
└── docs/
    ├── Guia_Evac_Lab.pdf  # guía de uso e interpretación (español)
    └── img/               # capturas
```

## Autor

**Yasmany Fernández-Fernández** — Doctorando en Ciencias Matemáticas, Universidad de La Habana (MATCOM); Docente Investigador, Universidad Politécnica Estatal del Carchi (UPEC), Ecuador. ORCID: [0000-0002-9530-4028](https://orcid.org/0000-0002-9530-4028)

Si usa este software, por favor cítelo según `CITATION.cff`.
