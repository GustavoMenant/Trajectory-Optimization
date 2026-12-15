// O problema é resolvido pelo método quase-Newton SR1 com backtracking e condição de Armijo.
// Aqui só ficam os dados do problema, a função objetivo e o gradiente.
#include "Newton.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Eigen::Vector2d;
using Eigen::VectorXd;

struct Obstacle {
    double x, y; // centro do obstáculo
    double sigma; // raio de segurança
    double weight; // peso da penalidade
};

// Dados do problema
constexpr int n = 100;          // número de intervalos de tempo
constexpr int num_free = n - 1; // pontos que podem se mover (k = 1, ..., n-1)

const Vector2d start_point(0.0, 0.0); // ponto A
const Vector2d end_point(10.0, 10.0); // ponto B

const std::vector<Obstacle> obstacles = {
    { 3.0, 3.2, 0.8, 50.0 }, // coluna estrutural
    { 6.5, 6.0, 1.2, 80.0 }, // empilhadeira estacionada
    { 5.0, 7.5, 0.6, 30.0 }, // caixa de equipamento
};

// Posição de x_k e de y_k dentro do vetor z (vale para k = 1, ..., n-1)
int ix(int k) { return k - 1; }
int iy(int k) { return num_free + k - 1; }

// Ponto k da trajetória (k = 0, ..., n), já incluindo os extremos A e B
Vector2d point(const VectorXd& z, int k) {
    if (k == 0) return start_point;
    if (k == n) return end_point;
    return Vector2d(z(ix(k)), z(iy(k)));
}

// f(z) = soma dos quadrados dos passos + soma das penalidades dos obstáculos.
// A suavidade começa em k = 0, no passo de A até p_1. No enunciado a soma começa
// em k = 1, o que deixaria o ponto A fora da função objetivo.
// O termo dos obstáculos em k = n é constante (B é fixo), então ficou de fora.
double objective(const VectorXd& z) {
    double f = 0.0;

    // Suavidade |p_{k+1} - p_k|^2
    for (int k = 0; k < n; ++k) {
        f += (point(z, k + 1) - point(z, k)).squaredNorm();
    }

    // Penalidade dos obstáculos w * exp(-|p_k - c|^2 / (2 sigma^2))
    for (int k = 1; k <= num_free; ++k) {
        for (const Obstacle& obs : obstacles) {
            Vector2d d = point(z, k) - Vector2d(obs.x, obs.y);
            f += obs.weight * std::exp(-d.squaredNorm() / (2.0 * obs.sigma * obs.sigma));
        }
    }
    return f;
}

// Soma ao gradiente a contribuição do termo de suavidade
void add_smoothness_gradient(const VectorXd& z, VectorXd& grad) {
    for (int k = 1; k <= num_free; ++k) {
        // A derivada em relação a p_k é 2 * (2 p_k - p_{k-1} - p_{k+1})
        Vector2d g = 2.0 * (2.0 * point(z, k) - point(z, k - 1) - point(z, k + 1));
        grad(ix(k)) += g.x();
        grad(iy(k)) += g.y();
    }
}

// Soma ao gradiente a contribuição dos obstáculos.
void add_obstacle_gradient(const VectorXd& z, VectorXd& grad) {
    for (int k = 1; k <= num_free; ++k) {
        for (const Obstacle& obs : obstacles) {
            double s2 = obs.sigma * obs.sigma;
            Vector2d d = point(z, k) - Vector2d(obs.x, obs.y);
            double f = obs.weight * std::exp(-d.squaredNorm() / (2.0 * s2));

            grad(ix(k)) += -f * d.x() / s2;
            grad(iy(k)) += -f * d.y() / s2;
        }
    }
}

VectorXd gradient(const VectorXd& z) {
    VectorXd grad = VectorXd::Zero(2 * num_free);
    add_smoothness_gradient(z, grad);
    add_obstacle_gradient(z, grad);
    return grad;
}

// Saída do programa
void save_trajectory(const VectorXd& z, const std::string& filename) {
    std::ofstream file(filename);
    file << std::setprecision(10) << "[\n";
    for (int k = 0; k <= n; ++k) {
        Vector2d p = point(z, k);
        file << "  [" << p.x() << ", " << p.y() << "]" << (k < n ? "," : "") << "\n";
    }
    file << "]\n";
}

int main() {
    // O chute inicial é a reta de A até B (x_k = y_k = 0,1 * k)
    VectorXd z0(2 * num_free);
    for (int k = 1; k <= num_free; ++k) {
        z0(ix(k)) = 0.1 * k;
        z0(iy(k)) = 0.1 * k;
    }

    std::cout << "f inicial: " << objective(z0) << "\n";

    NewtonResult result = newton_sr1(objective, gradient, z0);

    std::cout << (result.converged ? "convergiu" : "NAO convergiu")
        << " em " << result.iterations << " iteracoes,"
        << " norma final do gradiente = " << result.gradient_norm << "\n"
        << "reinicios de B: " << result.restarts << ", perturbacoes: " << result.perturbations << "\n";
    std::cout << "f final: " << objective(result.x) << "\n";

    save_trajectory(result.x, "trajetoria.txt");
    std::cout << "trajetoria salva em trajetoria.txt\n";
}