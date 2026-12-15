#include "Newton.hpp"

#include <cmath>
#include <iostream>
#include <random>

using Eigen::MatrixXd;
using Eigen::VectorXd;

// Atualização SR1 (simétrica de posto 1) da aproximação da Hessiana.
// Usa o passo s = x_{k+1} - x_k e a variação do gradiente y = grad_{k+1} - grad_k.
// A nova B satisfaz B s = y. Com r = y - B s, a atualização é ignorada se r^T s é quase zero.
void update_hessian_sr1(MatrixXd& B, const VectorXd& s, const VectorXd& y) {
    VectorXd r = y - B * s;
    double denominator = r.dot(s);
    if (std::abs(denominator) < 1e-8 * s.norm() * r.norm()) return;

    B += (r * r.transpose()) / denominator;
}


NewtonResult newton_sr1(const Function& f, const Gradient& gradient, const VectorXd& x0, const NewtonOptions& options) {
    VectorXd x = x0;
    VectorXd grad = gradient(x);

    // Primeira aproximação da Hessiana
    const MatrixXd B0 = options.initial_hessian_scale * MatrixXd::Identity(x.size(), x.size());
    MatrixXd B = B0;

    // Perturbação aleatória para o caso de estagnação (semente fixa)
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> perturbation(-options.perturbation, options.perturbation);

    int iter = 0, restarts = 0, perturbations = 0;
    while (iter < options.max_iterations && grad.norm() >= options.tolerance) {
        if (options.verbose && iter % 20 == 0) {
            std::cout << "iteracao: " << iter << ", norma do gradiente = " << grad.norm() << "\n";
        }

        // Direção de Newton d_k = B_k^{-1} * (-grad f(x_k))
        VectorXd d = B.inverse() * (-grad);

        // A SR1 não garante B definida positiva. Se d não for direção de descida
        // (grad^T d >= 0), B volta a ser B_0
        if (grad.dot(d) >= 0.0) {
            B = B0;
            d = B.inverse() * (-grad);
            ++restarts;
        }

        // Backtracking com a condição de Armijo. O contador é zerado a cada iteração
        const double fx = f(x);
        const double slope = grad.dot(d);
        double lambda = 1.0;
        int reductions = 0;
        bool accepted = true;
        while (f(x + lambda * d) > fx + options.armijo_c * lambda * slope) {
            lambda *= 0.5;
            if (++reductions > options.max_reductions) {
                accepted = false;
                break;
            }
        }

        if (accepted) {
            // x_{k+1} = x_k + lambda_k d_k
            VectorXd x_new = x + lambda * d;
            VectorXd grad_new = gradient(x_new);

            // A Hessiana é atualizada por SR1 com o passo dado e a variação do gradiente
            update_hessian_sr1(B, x_new - x, grad_new - grad);

            x = x_new;
            grad = grad_new;
        } else {
            // Na estagnação, x_{k+1} é x_k com cada componente alterada por um valor aleatório pequeno
            for (int i = 0; i < x.size(); ++i) x(i) += perturbation(rng);
            grad = gradient(x);
            ++perturbations;
        }
        ++iter;
    }

    return { x, iter, grad.norm(), grad.norm() < options.tolerance, restarts, perturbations };
}