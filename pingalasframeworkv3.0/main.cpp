#include <iostream>
#include <vector>
#include <memory>
#include <random>
#include <algorithm>
#include "derv/nasty.h"
#include "derv/neuron.h"
#include "derv/RNN.h"
using namespace std;
/*
const int LONG_SEQ = 5;

struct Secuencia { vector<double> bits; double etiqueta; };

Secuencia generar(mt19937& gen){
	uniform_int_distribution<int> bit(0, 1);
	Secuencia s;
	int unos = 0;
	for(int t = 0; t < LONG_SEQ; t++){
		int b = bit(gen);
		s.bits.push_back(b);
		unos += b;
	}
	s.etiqueta = (unos >= 3) ? 1.0 : 0.0;  
	return s;
}

shared_ptr<value> forward_seq(RNN& rnn, MLP& mlp, const Secuencia& s){
	rnn.reset();
	vector<shared_ptr<value>> h;
	for(int t = 0; t < LONG_SEQ; t++){
		vector<shared_ptr<value>> x = { make_shared<value>(s.bits[t]) };
		h = rnn(x);
	}
	return mlp(h)[0];
}

int main(){
	static random_device rd;
	static mt19937 gen(rd());

	RNN mi_rnn(1, {8});
	MLP mi_mlp(8, {1});

	vector<shared_ptr<value>> params = mi_rnn.parameter();
	vector<shared_ptr<value>> params_mlp = mi_mlp.parameter();
	params.insert(params.end(), params_mlp.begin(), params_mlp.end());
	cout << "Total de parametros: " << params.size() << endl;

	vector<Secuencia> dataset;
	for(int i = 0; i < 200; i++) dataset.push_back(generar(gen));

	int epocas = 60;
	double rate = 0.05;
	double clip = 5.0;

	for(int epoca = 0; epoca < epocas; epoca++){
		shuffle(dataset.begin(), dataset.end(), gen);
		double loss_total = 0.0;
		for(auto& s : dataset){
			for(auto& p : params) p->grad = 0.0;

			auto y_pred = forward_seq(mi_rnn, mi_mlp, s);
			auto y_real = make_shared<value>(s.etiqueta);
			shared_ptr<value> diff;
			auto loss = perdida(diff, y_real, y_pred);

			backward(loss);  

			for(auto& p : params){   
				if(p->grad > clip) p->grad = clip;
				if(p->grad < -clip) p->grad = -clip;
			}
			for(auto& p : params) actualizar(p, rate);
			loss_total += loss->data;
		}
		if(epoca % 10 == 0 || epoca == epocas - 1)
			cout << "Epoca " << epoca << " - loss: " << loss_total / dataset.size() << endl;
	}

	int aciertos = 0, total = 200;
	for(int i = 0; i < total; i++){
		Secuencia s = generar(gen);
		double y = forward_seq(mi_rnn, mi_mlp, s)->data;
		if((y > 0.5 ? 1.0 : 0.0) == s.etiqueta) aciertos++;
	}
	cout << "Accuracy en secuencias nuevas: " << aciertos << "/" << total << endl;
	return 0;
}
*/