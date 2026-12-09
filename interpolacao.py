"""
Interpolação polinomial: Método de Newton (diferenças divididas) e Método de Lagrange.

Entrada : quantidade de nós e os pares (x, f(x)).
Saída   : polinômios no terminal e gráfico com o polinômio interpolador.

Requisitos: pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- Newton
def diferencas_divididas(x, y):
    """Retorna os coeficientes do polinômio de Newton: f[x0], f[x0,x1], ..."""
    n = len(x)
    tabela = np.zeros((n, n))
    tabela[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            tabela[i, j] = (tabela[i + 1, j - 1] - tabela[i, j - 1]) / (x[i + j] - x[i])
    return tabela[0, :], tabela


def newton_avaliar(coef, x_nos, xv):
    """Avalia o polinômio de Newton em xv (esquema de Horner)."""
    xv = np.asarray(xv, dtype=float)
    p = np.full_like(xv, coef[-1])
    for k in range(len(coef) - 2, -1, -1):
        p = p * (xv - x_nos[k]) + coef[k]
    return p


def newton_expandido(coef, x_nos):
    """Polinômio de Newton expandido em potências de x (objeto np.poly1d)."""
    p = np.poly1d([coef[-1]])
    for k in range(len(coef) - 2, -1, -1):
        p = p * np.poly1d([1, -x_nos[k]]) + coef[k]
    return p


# ---------------------------------------------------------------- Lagrange
def lagrange_avaliar(x_nos, y_nos, xv):
    """Avalia o polinômio de Lagrange em xv."""
    xv = np.asarray(xv, dtype=float)
    n = len(x_nos)
    resultado = np.zeros_like(xv)
    for i in range(n):
        L = np.ones_like(xv)
        for j in range(n):
            if j != i:
                L *= (xv - x_nos[j]) / (x_nos[i] - x_nos[j])
        resultado += y_nos[i] * L
    return resultado


def lagrange_expandido(x_nos, y_nos):
    """Polinômio de Lagrange expandido em potências de x (objeto np.poly1d)."""
    n = len(x_nos)
    total = np.poly1d([0.0])
    for i in range(n):
        Li = np.poly1d([1.0])
        for j in range(n):
            if j != i:
                Li = Li * np.poly1d([1, -x_nos[j]]) / (x_nos[i] - x_nos[j])
        total = total + y_nos[i] * Li
    return total


# ---------------------------------------------------------------- Entrada
def ler_dados():
    while True:
        try:
            n = int(input("Quantidade de nós: "))
            if n >= 2:
                break
            print("Informe pelo menos 2 nós.")
        except ValueError:
            print("Digite um número inteiro.")

    x, y = [], []
    for i in range(n):
        while True:
            try:
                xi = float(input(f"x{i}: ").replace(",", "."))
                yi = float(input(f"f(x{i}): ").replace(",", "."))
                if xi in x:
                    print("Já existe um nó com esse x. Os valores de x devem ser distintos.")
                    continue
                x.append(xi)
                y.append(yi)
                break
            except ValueError:
                print("Valor inválido, tente de novo.")

    # ordena por x (melhora a leitura do gráfico)
    ordem = np.argsort(x)
    return np.array(x)[ordem], np.array(y)[ordem]


# ---------------------------------------------------------------- Principal
def main():
    x, y = ler_dados()
    n = len(x)

    coef, tabela = diferencas_divididas(x, y)

    print("\n--- Tabela de diferenças divididas ---")
    for i in range(n):
        linha = "  ".join(f"{tabela[i, j]:12.6f}" for j in range(n - i))
        print(f"x = {x[i]:10.4f} | {linha}")

    p_newton = newton_expandido(coef, x)
    p_lagrange = lagrange_expandido(x, y)

    print(f"\nPolinômio de Newton (grau {n - 1}):")
    print(p_newton)
    print(f"\nPolinômio de Lagrange (grau {n - 1}):")
    print(p_lagrange)
    print("\n(Os dois polinômios são o mesmo: o interpolador de grau n-1 é único.)")

    # ----------------------------------------------------------- Gráfico
    margem = 0.15 * (x.max() - x.min())
    xs = np.linspace(x.min() - margem, x.max() + margem, 500)
    y_newton = newton_avaliar(coef, x, xs)
    y_lagrange = lagrange_avaliar(x, y, xs)

    plt.figure(figsize=(9, 6))
    plt.plot(xs, y_newton, color="tab:blue", linewidth=2.5, label="Newton")
    plt.plot(xs, y_lagrange, color="tab:orange", linestyle="--", linewidth=2, label="Lagrange")
    plt.scatter(x, y, color="red", zorder=5, s=60, label="Nós")
    plt.title(f"Interpolação polinomial (grau {n - 1})")
    plt.xlabel("x")
    plt.ylabel("P(x)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
