# 🧠 Pingalas Framework v3.0

Mini framework de redes neuronales en **C++** construido sobre un motor de **autograd propio** (estilo micrograd). Incluye:

| Módulo | Descripción |
|--------|-------------|
| `nasty` | Motor de autograd: nodos `value`, operadores, `backward` |
| `neuron` | Neurona, capa y **MLP** |
| `RNN` | Red neuronal recurrente |
| `LSTM` | Red LSTM con compuertas f, i, g, o |
| `CNN` / `cpas` | Convolución, max-pooling y capas convolucionales |
| `extras.h` | Clase abstracta `modelo`, excepciones propias y plantilla `arreglo<T>` |

El `main.cpp` entrena una **LSTM** que aprende a recordar el primer bit de una secuencia de 8 bits, y después demuestra los requisitos del proyecto.

---

## 📁 Estructura

```
├── pingalasframeworkv3.0.dev   ← archivo de proyecto (Dev-C++)
├── main.cpp
├── Makefile
├── README.md
└── derv/
    ├── nasty.cpp / nasty.h
    ├── neuron.cpp / neuron.h
    ├── RNN.cpp / RNN.h
    ├── LSTM.cpp / LSTM.h
    ├── CNN.cpp / CNN.h
    ├── cpas.cpp / cpas.h
    └── extras.h
```

---

## ⚙️ Compilar y ejecutar

### Opción A: Dev-C++ (recomendada)

1. Abre **Embarcadero Dev-C++** (compilador TDM-GCC 9.2.0).
2. Ve a **File → Open Project or File** y selecciona **`pingalasframeworkv3.0.dev`**.
3. Configura el estándar de C++: **Tools → Compiler Options → Settings → Code Generation → Language standard (-std)** → `ISO C++17`.
4. Si tu versión lo necesita, agrega `-pthread` en **Compiler Options → Linker → Linker command line**.
5. Compila todo desde cero con **Execute → Rebuild All** (`Ctrl+F12`).
6. Ejecuta con **Execute → Run** (`F10`) o directamente **Compile & Run** (`F11`).

> 💡 Siempre usa **Rebuild All** después de editar un `.h`. Dev-C++ no recompila los `.cpp` que dependen de él y puede salir un error de enlace como `undefined reference to vtable for ...`.

### Opción B: Terminal con Makefile

```bash
make                 # compila y genera ./nn
./nn                 # entrena la LSTM, luego corre los requisitos y el benchmark
./nn 1000            # benchmark con 1000 muestras

make asan            # compila con AddressSanitizer
./nn_asan 100        # verifica 0 fugas de memoria
make clean
```

---

## 📊 Qué hace al ejecutarse

1. **Demo LSTM:** entrena 60 épocas y muestra loss, accuracy de entrenamiento y de prueba, y ejemplos de predicción.
2. **Requisitos del proyecto:** polimorfismo, archivo binario, operador `<<`, excepciones y benchmark secuencial vs concurrente.

Ejemplo de salida de la demo:

```
=== LSTM: recordar el primer bit de una secuencia de 8 ===
Epoca  Loss train  Acc train   Acc test    Loss (barra)
--------------------------------------------------------
0      0.25000     50.0        49.0        ########################################
...
```

---

## ✅ Requisitos cubiertos

| Requisito | Dónde está |
|-----------|-----------|
| POO y polimorfismo | Clase abstracta `modelo` (destructor virtual); `MLP`, `RNN` y `LSTM` heredan de ella |
| Sobrecarga de operadores | `+`, `-`, `*` sobre `shared_ptr<value>` y `<<` para imprimir |
| Memoria dinámica (RAII) | `arreglo<T>` con regla de tres (`new[]`/`delete[]`) |
| Plantillas | `arreglo<T>`, contenedor genérico propio |
| Excepciones | Jerarquía `error_nn` → `error_dim`, `error_archivo` |
| Archivos | `guardar()` / `cargar()` de pesos en binario (`pesos.bin`) |
| Multihilos | `concurrente()` con `thread`, `mutex` y `atomic` |
| Rendimiento | Benchmark con `chrono`: secuencial vs concurrente (speedup) |
| Ingeniería básica | Repositorio git, Makefile y este README |

---

## 🛠️ Requisitos del entorno

- Compilador con soporte **C++17** (TDM-GCC 9.2.0 o superior, g++ en Linux/macOS)
- Soporte de hilos (`-pthread`)

---

## 👥 Equipo

_Agrega aquí los nombres de los integrantes._
