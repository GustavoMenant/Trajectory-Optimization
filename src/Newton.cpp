#include "Newton.hpp"

#include <iostream>

using Eigen::MatrixXd;
using Eigen::VectorXd;

// Técnica SR1 (simétrica de posto 1) para a aproximação da Hessiana
// s = x_{k+1} - x_k e a variação do gradiente y = grad_{k+1} - grad_k.
// 
//void update_hessian_sr1(MatrixXd& B, const VectorXd& s, const VectorXd& y) {
//    VectorXd r = y - B * s;
//    double denominator = r.dot(s);
//    if (std::abs(denominator) < 1e-8 * s.norm() * r.norm()) return;
//
//    B += (r * r.transpose()) / denominator;
//}

void update_hessian_bfgs(MatrixXd& B, const VectorXd& s, const VectorXd& y) {
    double ys = y.dot(s);
    if (ys <= 1e-10) return; // sem curvatura positiva => mantém B como está

    VectorXd Bs = B * s;
    B += (y * y.transpose()) / ys - (Bs * Bs.transpose()) / s.dot(Bs);
}


NewtonResult newton_bfgs(const Gradient& gradient, const VectorXd& x0, const NewtonOptions& options) {
    VectorXd x = x0;
    VectorXd grad = gradient(x);

    // Primeira aproximação da Hessiana
    MatrixXd B = options.initial_hessian_scale * MatrixXd::Identity(x.size(), x.size());

    int iter = 0;
    while (iter < options.max_iterations && grad.norm() >= options.tolerance) {
        if (options.verbose && iter % 20 == 0) {
            std::cout << "iteracao: " << iter << ", norma do gradiente = " << grad.norm() << "\n";
        }

        // Direção de Newton: d_k = B_k^{-1} * (-grad f(x_k))
        VectorXd d = B.inverse() * (-grad);

        // Passo de Newton "puro" (sem busca linear): x_{k+1} = x_k + d_k
        VectorXd x_new = x + d;
        VectorXd grad_new = gradient(x_new);

        // A Hessiana é atualizada por BFGS com o passo dado e a variação do gradiente
        update_hessian_bfgs(B, x_new - x, grad_new - grad);

        x = x_new;
        grad = grad_new;
        ++iter;
    }

    return { x, iter, grad.norm(), grad.norm() < options.tolerance };
}