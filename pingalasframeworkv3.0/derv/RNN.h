#ifndef RNN_H
#define RNN_H
#include<vector>
#include<memory>
#include"nasty.h"
#include"neuron.h"
using namespace std;

class rcapa{
public:
	vector<neurona> neurons;               
	vector<vector<shared_ptr<value>>> whh;   
	vector<vector<shared_ptr<value>>> ht;   
	int conth;
	
	rcapa(int entradas, int neu);
	
	vector<shared_ptr<value>> operator()(const vector<shared_ptr<value>>& x);
	void reset();  
	void cortar();  
	vector<shared_ptr<value>> parameter();
};

class RNN : public modelo{
public:
	vector<rcapa> rcapass;
	
	RNN(int entradas, const vector<int>& ncapas);
	
	vector<shared_ptr<value>> operator()(vector<shared_ptr<value>> x);
	void reset();
	void cortar();
	vector<shared_ptr<value>> parameter();
};

#endif
