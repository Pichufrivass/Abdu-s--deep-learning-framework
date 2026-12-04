#include <iostream>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <random>
#include <algorithm>
#include <string>
#include "derv/neuron.h"
#include "derv/RNN.h"
#include "derv/LSTM.h"

using clk = chrono::steady_clock;

double perdida_muestra(MLP& m, const arreglo<double>& X, const arreglo<double>& Y, int d, int i) {
    vector<shared_ptr<value>> x;
    for (int k = 0; k < d; k++) x.push_back(make_shared<value>(X[i * d + k]));
    double e = m(x)[0]->data - Y[i];
    return e * e;
}

double concurrente(MLP& m, const arreglo<double>& X, const arreglo<double>& Y, int d, int N, int nh) {
    double total = 0; mutex mtx; atomic<int> sig(0);
    vector<thread> hs;
    for (int t = 0; t < nh; t++)
        hs.emplace_back([&] {
            double local = 0; int i;
            while ((i = sig++) < N) local += perdida_muestra(m, X, Y, d, i);
            lock_guard<mutex> lk(mtx); total += local;
        });
    for (auto& h : hs) h.join();
    return total;
}


const int LONG_SEQ = 8;
const int HIDDEN   = 8;

struct Secuencia { vector<double> bits; double etiqueta; };

Secuencia generar(mt19937& gen){
	uniform_int_distribution<int> bit(0, 1);
	Secuencia s;
	for(int t = 0; t < LONG_SEQ; t++) s.bits.push_back(bit(gen));
	s.etiqueta = s.bits[0];
	return s;
}

shared_ptr<value> forward_seq(LSTM& lstm, MLP& mlp, const Secuencia& s){
	lstm.reset();
	vector<shared_ptr<value>> h;
	for(int t = 0; t < LONG_SEQ; t++){
		vector<shared_ptr<value>> x = { make_shared<value>(s.bits[t]) };
		h = lstm(x);
	}
	return mlp(h)[0];
}

double evaluar(LSTM& lstm, MLP& mlp, const vector<Secuencia>& datos, double& loss_out){
	int aciertos = 0;
	double loss = 0.0;
	for(const auto& s : datos){
		double y = forward_seq(lstm, mlp, s)->data;
		loss += (s.etiqueta - y) * (s.etiqueta - y);
		if((y > 0.5 ? 1.0 : 0.0) == s.etiqueta) aciertos++;
	}
	loss_out = loss / datos.size();
	return 100.0 * aciertos / datos.size();
}

string barra(double loss, double max_loss){
	int n = (int)(40.0 * loss / max_loss);
	if(n < 0) n = 0;
	if(n > 40) n = 40;
	return string(n, '#');
}

void demo_lstm(){
	static random_device rd;
	static mt19937 gen(rd());

	LSTM mi_lstm(1, {HIDDEN});
	MLP  mi_mlp(HIDDEN, {1});

	vector<shared_ptr<value>> params = mi_lstm.parameter();
	vector<shared_ptr<value>> params_mlp = mi_mlp.parameter();
	params.insert(params.end(), params_mlp.begin(), params_mlp.end());

	cout << "=== LSTM: recordar el primer bit de una secuencia de " << LONG_SEQ << " ===\n";
	cout << "Total de parametros: " << params.size() << "\n\n";

	vector<Secuencia> train, test;
	for(int i = 0; i < 200; i++) train.push_back(generar(gen));
	for(int i = 0; i < 100; i++) test.push_back(generar(gen));

	const int    epocas = 60;
	const double rate   = 0.05;
	const double clip   = 5.0;

	cout << left << setw(7) << "Epoca" << setw(12) << "Loss train" << setw(12) << "Acc train"
	     << setw(12) << "Acc test" << "Loss (barra)\n";
	cout << string(80, '-') << "\n";

	double loss_inicial = -1.0;

	for(int epoca = 0; epoca < epocas; epoca++){
		shuffle(train.begin(), train.end(), gen);
		double loss_total = 0.0;
		int aciertos = 0;

		for(auto& s : train){
			for(auto& p : params) p->grad = 0.0;

			auto y_pred = forward_seq(mi_lstm, mi_mlp, s);
			auto y_real = make_shared<value>(s.etiqueta);
			shared_ptr<value> diff;
			auto loss = perdida(diff, y_real, y_pred);

			backward(loss);

			for(auto& p : params){
				if(p->grad >  clip) p->grad =  clip;
				if(p->grad < -clip) p->grad = -clip;
			}
			for(auto& p : params) actualizar(p, rate);

			loss_total += loss->data;
			if((y_pred->data > 0.5 ? 1.0 : 0.0) == s.etiqueta) aciertos++;
		}

		double loss_prom = loss_total / train.size();
		if(loss_inicial < 0) loss_inicial = loss_prom;

		if(epoca % 3 == 0 || epoca == epocas - 1){
			double loss_test;
			double acc_test = evaluar(mi_lstm, mi_mlp, test, loss_test);
			cout << left << setw(7) << epoca
			     << setw(12) << fixed << setprecision(5) << loss_prom
			     << setw(12) << setprecision(1) << (100.0 * aciertos / train.size())
			     << setw(12) << acc_test
			     << barra(loss_prom, loss_inicial) << "\n";
		}
	}

	vector<Secuencia> nuevas;
	for(int i = 0; i < 300; i++) nuevas.push_back(generar(gen));
	double loss_final;
	double acc = evaluar(mi_lstm, mi_mlp, nuevas, loss_final);
	cout << "\nAccuracy en 300 secuencias nuevas: " << setprecision(1) << acc
	     << "%  (loss " << setprecision(5) << loss_final << ")\n";

	// ---- Algunos ejemplos ----
	cout << "\nEjemplos (secuencia -> prediccion, esperado):\n";
	for(int i = 0; i < 8; i++){
		const Secuencia& s = nuevas[i];
		double y = forward_seq(mi_lstm, mi_mlp, s)->data;
		for(double b : s.bits) cout << (int)b;
		cout << "  ->  " << setprecision(3) << y << "  (esperado " << (int)s.etiqueta << ")  "
		     << ((y > 0.5 ? 1.0 : 0.0) == s.etiqueta ? "OK" : "FALLO") << "\n";
	}
}

void demo_requisitos(int N, int nh){
    const int D = 8;
    MLP m(D, {16, 1}); RNN rnn(3, {4}); LSTM lstm(3, {4});
    
    vector<modelo*> modelos = {&m, &rnn, &lstm};
    for (auto* p : modelos) cout << "parametros: " << p->parameter().size() << "\n";
    m.guardar("pesos.bin"); m.cargar("pesos.bin");
    cout << *m.parameter()[0] << "\n";

    try { vector<shared_ptr<value>> mal(1, make_shared<value>(1.0)); rnn(mal); }
    catch (const error_nn& e) { cout << "Error capturado: " << e.what() << "\n"; }
    try { m.cargar("noexiste.bin"); }
    catch (const error_nn& e) { cout << "Error capturado: " << e.what() << "\n"; }

    arreglo<double> X(N * D), Y(N);
    for (int i = 0; i < N * D; i++) X[i] = sin(i * 0.1);
    for (int i = 0; i < N; i++) Y[i] = cos(i * 0.1);

    auto t0 = clk::now(); double a = 0;
    for (int i = 0; i < N; i++) a += perdida_muestra(m, X, Y, D, i);
    double ts = chrono::duration<double>(clk::now() - t0).count();

    t0 = clk::now(); double b = concurrente(m, X, Y, D, N, nh);
    double tc = chrono::duration<double>(clk::now() - t0).count();

    cout << "modo        hilos  tiempo(s)  speedup  perdida\n"
         << "secuencial  1      " << ts << "   1.00     " << a << "\n"
         << "concurrente " << nh << "      " << tc << "   " << ts / tc << "     " << b << "\n";
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 500;
    int nh = thread::hardware_concurrency(); if (nh == 0) nh = 4;
    try {
        demo_lstm();                                  
        demo_requisitos(N, nh);
    } catch (const exception& e) { cerr << "Error fatal: " << e.what() << "\n"; return 1; }
    return 0;
}