#include "RNN.h"
#include <random>
#include <cmath>

rcapa::rcapa(int entradas, int neu){
	conth = 0;
	for(int i = 0; i < neu; i++){
		neurons.push_back(neurona(entradas, false));
	}
	static random_device rd;
	static mt19937 gen(rd());
	double escala = 1.0 / sqrt((double)neu);
	uniform_real_distribution<double> dis_w(-escala, escala);
	for(int i = 0; i < neu; i++){
		vector<shared_ptr<value>> w;
		for(int a = 0; a < neu; a++){
			w.push_back(make_shared<value>(dis_w(gen)));
		}
		whh.push_back(w);
	}
	reset();
}

void rcapa::reset(){
	ht.clear();
	vector<shared_ptr<value>> inicial;
	for(size_t i = 0; i < neurons.size(); i++){
		inicial.push_back(make_shared<value>(0.0));
	}
	ht.push_back(inicial);
	conth = 0;
}

void rcapa::cortar(){
	vector<shared_ptr<value>> ultimo;
	for(size_t i = 0; i < ht.back().size(); i++){
		ultimo.push_back(make_shared<value>(ht.back()[i]->data));
	}
	ht.clear();
	ht.push_back(ultimo);
	conth = 0;
}

vector<shared_ptr<value>> rcapa::operator()(const vector<shared_ptr<value>>& x){
	vector<shared_ptr<value>> salidas;
	for(size_t i = 0; i < neurons.size(); i++){
		shared_ptr<value> estado = neurons[i](x);   
		for(size_t a = 0; a < neurons.size(); a++){
			estado = estado + ht[conth][a] * whh[i][a];   
		}
		salidas.push_back(tanh_v(estado));
	}
	ht.push_back(salidas);
	conth++;
	return salidas;
}

vector<shared_ptr<value>> rcapa::parameter(){
	vector<shared_ptr<value>> p;
	for(size_t i = 0; i < neurons.size(); i++){
		vector<shared_ptr<value>> neuron_p = neurons[i].parameter();
		p.insert(p.end(), neuron_p.begin(), neuron_p.end());
	}
	for(size_t i = 0; i < whh.size(); i++){
		p.insert(p.end(), whh[i].begin(), whh[i].end());
	}
	return p;
}

RNN::RNN(int entradas, const vector<int>& ncapas){
	vector<int> tamano = {entradas};
	tamano.insert(tamano.end(), ncapas.begin(), ncapas.end());
	for(size_t i = 0; i < ncapas.size(); i++){
		rcapass.push_back(rcapa(tamano[i], tamano[i+1]));
	}
}

vector<shared_ptr<value>> RNN::operator()(vector<shared_ptr<value>> x){
	for(size_t i = 0; i < rcapass.size(); i++){
		x = rcapass[i](x);
	}
	return x;
}

void RNN::reset(){
	for(size_t i = 0; i < rcapass.size(); i++) rcapass[i].reset();
}

void RNN::cortar(){
	for(size_t i = 0; i < rcapass.size(); i++) rcapass[i].cortar();
}

vector<shared_ptr<value>> RNN::parameter(){
	vector<shared_ptr<value>> p;
	for(size_t i = 0; i < rcapass.size(); i++){
		vector<shared_ptr<value>> capa_p = rcapass[i].parameter();
		p.insert(p.end(), capa_p.begin(), capa_p.end());
	}
	return p;
}