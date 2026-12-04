#ifndef EXTRAS_H
#define EXTRAS_H
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include "nasty.h"

struct error_nn      : std::runtime_error { using std::runtime_error::runtime_error; };
struct error_dim     : error_nn { using error_nn::error_nn; };
struct error_archivo : error_nn { using error_nn::error_nn; };

class modelo {
public:
    virtual std::vector<std::shared_ptr<value>> parameter() = 0;
    virtual ~modelo() {}
    void guardar(const std::string& ruta) {
        std::ofstream f(ruta, std::ios::binary);
        if (!f) throw error_archivo("no se pudo abrir " + ruta);
        for (auto& p : parameter()) f.write((char*)&p->data, sizeof(double));
    }
    void cargar(const std::string& ruta) {
        std::ifstream f(ruta, std::ios::binary);
        if (!f) throw error_archivo("no se pudo abrir " + ruta);
        for (auto& p : parameter())
            if (!f.read((char*)&p->data, sizeof(double))) throw error_archivo("archivo incompleto");
    }
};
template <class T>
class arreglo {
    T* p; size_t n;
public:
    explicit arreglo(size_t n = 0) : p(n ? new T[n]() : nullptr), n(n) {}
    arreglo(const arreglo& o) : p(o.n ? new T[o.n] : nullptr), n(o.n) { std::copy(o.p, o.p + n, p); }
    arreglo& operator=(const arreglo& o) { arreglo t(o); std::swap(p, t.p); std::swap(n, t.n); return *this; }
    ~arreglo() { delete[] p; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
    size_t size() const { return n; }
};
#endif