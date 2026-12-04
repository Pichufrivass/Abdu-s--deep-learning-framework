#ifndef LSTM_H
#define LSTM_H
#include<vector>
#include<memory>
#include"nasty.h"
#include"neuron.h"
using namespace std;

class lneurona{
public:
	neurona f, i, g, o;            
	vector<shared_ptr<value>> uf, ui, ug, uo;  
	
	lneurona(int entradas, int neu);
	
	void paso(const vector<shared_ptr<value>>& x,const vector<shared_ptr<value>>& h_prev,const shared_ptr<value>& c_prev, shared_ptr<value>& h, shared_ptr<value>& c);
	
	vector<shared_ptr<value>> parameter();
};

class lcapa{
public:
	vector<lneurona> neurons;
	vector<vector<shared_ptr<value>>> ht;  
	vector<vector<shared_ptr<value>>> ct;   
	int cont;
	
	lcapa(int entradas, int neu);
	
	vector<shared_ptr<value>> operator()(const vector<shared_ptr<value>>& x);
	void reset();  
	void cortar();   
	vector<shared_ptr<value>> parameter();
};

class LSTM : public modelo{
public:
	vector<lcapa> lcapass;
	
	LSTM(int entradas, const vector<int>& ncapas);
	
	vector<shared_ptr<value>> operator()(vector<shared_ptr<value>> x);
	void reset();
	void cortar();
	vector<shared_ptr<value>> parameter();
};

#endif