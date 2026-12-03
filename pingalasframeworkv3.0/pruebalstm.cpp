#include <iostream>
#include <iomanip>
#include <vector>
#include <memory>
#include <random>
#include <algorithm>
#include <string>
#include "derv/nasty.h"
#include "derv/neuron.h"
#include "derv/LSTM.h"
using namespace std;

// ---------------------------------------------------------------
// Tarea: memoria a largo plazo.
// Se le da una secuencia de LONG_SEQ bits y la etiqueta es el
// PRIMER bit. Los demas bits son ruido que hay que ignorar.
// ---------------------------------------------------------------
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

int main(){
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

	// ---- Evaluacion final en secuencias nuevas ----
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
	return 0;
}