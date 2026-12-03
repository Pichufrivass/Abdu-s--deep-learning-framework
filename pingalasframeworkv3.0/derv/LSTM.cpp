#include "LSTM.h"
#include <random>
#include <cmath>

static vector<shared_ptr<value>> crear_u(int neu, mt19937& gen){
	double escala = 1.0 / sqrt((double)neu);
	uniform_real_distribution<double> dis_w(-escala, escala);
	vector<shared_ptr<value>> w;
	for(int a = 0; a < neu; a++){
		w.push_back(make_shared<value>(dis_w(gen)));
	}
	return w;
}

static shared_ptr<value> sumar_recurrente(shared_ptr<value> estado,const vector<shared_ptr<value>>& w,const vector<shared_ptr<value>>& h_prev){
	for(size_t k = 0; k < w.size(); k++){
		estado = estado + h_prev[k] * w[k];
	}
	return estado;
}

static void agregar(vector<shared_ptr<value>>& p, const vector<shared_ptr<value>>& nuevos){
	p.insert(p.end(), nuevos.begin(), nuevos.end());
}



lneurona::lneurona(int entradas, int neu): f(entradas, false), i(entradas, false), g(entradas, false), o(entradas, false){
	static random_device rd;
	static mt19937 gen(rd());
	f.b->data = 1.0; 
	uf = crear_u(neu, gen);
	ui = crear_u(neu, gen);
	ug = crear_u(neu, gen);
	uo = crear_u(neu, gen);
}

void lneurona::paso(const vector<shared_ptr<value>>& x, const vector<shared_ptr<value>>& h_prev, const shared_ptr<value>& c_prev, shared_ptr<value>& h, shared_ptr<value>& c){
	auto fv = sigmoid(sumar_recurrente(f(x), uf, h_prev));
	auto iv = sigmoid(sumar_recurrente(i(x), ui, h_prev));
	auto gv = tanh_v (sumar_recurrente(g(x), ug, h_prev));
	auto ov = sigmoid(sumar_recurrente(o(x), uo, h_prev));
	
	c = fv * c_prev + iv * gv;   
	h = ov * tanh_v(c);                  
}

vector<shared_ptr<value>> lneurona::parameter(){
	vector<shared_ptr<value>> p;
	agregar(p, f.parameter());
	agregar(p, i.parameter());
	agregar(p, g.parameter());
	agregar(p, o.parameter());
	agregar(p, uf);
	agregar(p, ui);
	agregar(p, ug);
	agregar(p, uo);
	return p;
}

lcapa::lcapa(int entradas, int neu){
	cont = 0;
	for(int j = 0; j < neu; j++){
		neurons.push_back(lneurona(entradas, neu));
	}
	reset();
}

void lcapa::reset(){
	ht.clear();
	ct.clear();
	vector<shared_ptr<value>> h0, c0;
	for(size_t j = 0; j < neurons.size(); j++){
		h0.push_back(make_shared<value>(0.0));
		c0.push_back(make_shared<value>(0.0));
	}
	ht.push_back(h0);
	ct.push_back(c0);
	cont = 0;
}

void lcapa::cortar(){
	vector<shared_ptr<value>> h_ult, c_ult;
	for(size_t j = 0; j < ht.back().size(); j++){
		h_ult.push_back(make_shared<value>(ht.back()[j]->data));
		c_ult.push_back(make_shared<value>(ct.back()[j]->data));
	}
	ht.clear();
	ct.clear();
	ht.push_back(h_ult);
	ct.push_back(c_ult);
	cont = 0;
}

vector<shared_ptr<value>> lcapa::operator()(const vector<shared_ptr<value>>& x){
	vector<shared_ptr<value>> h_nuevo, c_nuevo;
	for(size_t j = 0; j < neurons.size(); j++){
		shared_ptr<value> h, c;
		neurons[j].paso(x, ht[cont], ct[cont][j], h, c);
		h_nuevo.push_back(h);
		c_nuevo.push_back(c);
	}
	ht.push_back(h_nuevo);
	ct.push_back(c_nuevo);
	cont++;
	return h_nuevo;
}

vector<shared_ptr<value>> lcapa::parameter(){
	vector<shared_ptr<value>> p;
	for(size_t j = 0; j < neurons.size(); j++){
		agregar(p, neurons[j].parameter());
	}
	return p;
}

LSTM::LSTM(int entradas, const vector<int>& ncapas){
	vector<int> tamano = {entradas};
	tamano.insert(tamano.end(), ncapas.begin(), ncapas.end());
	for(size_t i = 0; i < ncapas.size(); i++){
		lcapass.push_back(lcapa(tamano[i], tamano[i+1]));
	}
}

vector<shared_ptr<value>> LSTM::operator()(vector<shared_ptr<value>> x){
	for(size_t i = 0; i < lcapass.size(); i++){
		x = lcapass[i](x);
	}
	return x;
}

void LSTM::reset(){
	for(size_t i = 0; i < lcapass.size(); i++) lcapass[i].reset();
}

void LSTM::cortar(){
	for(size_t i = 0; i < lcapass.size(); i++) lcapass[i].cortar();
}

vector<shared_ptr<value>> LSTM::parameter(){
	vector<shared_ptr<value>> p;
	for(size_t i = 0; i < lcapass.size(); i++){
		agregar(p, lcapass[i].parameter());
	}
	return p;
}