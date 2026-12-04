# Mini framework de redes neuronales (autograd)
MLP, RNN, LSTM y CNN sobre un motor de autograd propio.
## Compilar y ejecutar
    make && ./nn            # benchmark secuencial vs concurrente
    make asan && ./nn_asan 100   # verificación de fugas con AddressSanitizer
