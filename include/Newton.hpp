#pragma once

// Método quase-Newton SR1 com backtracking e condição de Armijo
//   x_{k+1} = x_k + lambda_k * d_k,  com  d_k = -B_k^{-1} * grad f(x_k)
//
// A Hessiana B_k é aproximada pela fórmula SR1 a partir dos gradientes.
// O passo lambda_k começa em 1 e é dividido por 2 até valer a condição de Armijo
//   f(x_k + lambda d_k) <= f(x_k) + c * lambda * grad f(x_k)^T d_k
// Se lambda for reduzido mais de max_reductions vezes, o backtracking para.
// Então x_{k+1} é x_k com todas as componentes alteradas por um valor aleatório pequeno.

#include <Eigen/Dense>

#include <functional>

// Funções que devolvem f(x) e o gradiente de f no ponto x
using Function = std::function<double(const Eigen::VectorXd&)>;
using Gradient = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

// Valores padrão dos parâmetros
struct NewtonOptions {
    int max_iterations = 2000;
    double tolerance = 1e-6;
    double initial_hessian_scale = 10.0; // B_0 = escala * I
    double armijo_c = 1e-4;              // constante da condição de Armijo
    int max_reductions = 10;             // limite de reduções de lambda por iteração
    double perturbation = 1e-6;          // tamanho máximo da perturbação aleatória
    bool verbose = true;
};

struct NewtonResult {
    Eigen::VectorXd x;
    int iterations;
    double gradient_norm;
    bool converged;
    int restarts;        // vezes em que B voltou a B_0 (d não era direção de descida)
    int perturbations;   // vezes em que o backtracking foi interrompido
};

// Atualização da Hessiana via SR1
void update_hessian_sr1(Eigen::MatrixXd& B, const Eigen::VectorXd& s, const Eigen::VectorXd& y);

// Minimiza f a partir de x0
NewtonResult newton_sr1(const Function& f, const Gradient& gradient, const Eigen::VectorXd& x0,
    const NewtonOptions& options = NewtonOptions());