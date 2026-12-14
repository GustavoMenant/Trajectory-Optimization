#pragma once

// Método de Newton puro:
// x_{k+1} = x_k + d_k, s.a d_k = -B_k^{-1} * grad f(x_k)
// 
// A Hessiana B_k não é aproximada pela fórmula BFGS a partir dos gradientes.

#include <Eigen/Dense>

#include <functional>

// Função que devolve o gradiente de f no ponto x
using Gradient = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

// Utiliza esses valores por padrão:
struct NewtonOptions {
    int max_iterations = 2000;
    double tolerance = 1e-6;
    double initial_hessian_scale = 4.0;
    bool verbose = true;
};

struct NewtonResult {
    Eigen::VectorXd x;
    int iterations;
    double gradient_norm;
    bool converged;
};

// Atualização da Hessiana via BFGS 
void update_hessian_bfgs(Eigen::MatrixXd& B, const Eigen::VectorXd& s, const Eigen::VectorXd& y);

// Minimiza f a partir de x0 (só precisa do gradiente de f)
NewtonResult newton_bfgs(const Gradient& gradient, const Eigen::VectorXd& x0,
    const NewtonOptions& options = NewtonOptions());