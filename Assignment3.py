import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import trapezoid
from scipy.linalg import eigh_tridiagonal


def main():
    Z = 1
    #3.1

    # r_max, N = 12.0, 239
    # r = np.linspace(0.0, r_max,N+2)
    # dr = r[1]-r[0]

    r, dr = create_grid(r_max = 12.0, N = 239)
    print('Spacing between points =', dr, 'a0')

    r_inner = r[1:-1]

    u_H = 2.0 * r * np.exp(-r)

    #3.2
    norm_H = trapezoid(u_H**2, x = r)
    V_integrand = np.zeros_like(r)
    V_integrand[1:] = -u_H[1:]**2 / r[1:]

    V = trapezoid(V_integrand, x = r)

    print('Normalization:', norm_H)
    print('Potential Energy = ', V)
    print('The omitted proportion 1 - norm_H =', 1-norm_H, ', because it should be equal to one')

    # Q3_3()
    Q3_4_Q3_5()
    Q3_6()

def create_grid(r_max = 12.0, N = 239):
    r=np.linspace(0.0, r_max,N+2)
    dr = r[1]-r[0]
    return r, dr

def Q3_3():
    store_error = []
    N_spacing = [241, 121]
    for N in N_spacing:
        r, dr = create_grid(r_max = 12.0, N = N-2)
        # print(r.shape)

        u_H = 2.0 * r * np.exp(-r)
        
        ddu_H = np.zeros_like(r)
        ddu_H[1:-1] = (u_H[:-2] - 2* u_H[1:-1] + u_H[2:]) / dr**2
        ddu_H[0] = -4
        ddu_H[-1] = 0   # set -4 at start and 0 at end
    
        # calculate error from ddu_H and the analytical solution for d^2u/dr^2 
        ddu_exact = 2 * np.exp(-r) * (r -2)
        error = ddu_H - ddu_exact

        store_error.append(np.max(np.abs(error)))
    print('Max absolute error N',  N_spacing, ' = ', np.array(store_error))
    print('factor error increase =', store_error[1] / store_error[0])

def Q3_4_Q3_5():
    N = 239
    Z = 1
    r, dr = create_grid(r_max = 12.0, N = N)
    r_inner = r[1:-1]        
    u_H = 2.0 * r * np.exp(-r)
    u_H[0] = 0
    u_H[-1] = 0

    u_i_minus_1 = u_H[:-2] 
    u_inner = u_H[1:-1] 
    u_i_plus_1 = u_H[2:]

    ddu_H = np.zeros_like(r)
    ddu_H[1:-1] = (u_H[:-2] - 2* u_H[1:-1] + u_H[2:]) / dr**2

    diag = 1 / dr**2 - Z / r_inner
    offdiag = np.full(N-1, - 1/ (2 * dr**2))

    assert len(r_inner) == N
    assert len(diag)== N
    assert len(offdiag) == N-1

    energies, vectors = eigh_tridiagonal(
    diag, offdiag, select="i",select_range=(0,0)
    )
    epsilon=energies[0]
    x = vectors[:, 0]
    print('Ground state energy:', epsilon)
    print(np.sum(x**2), dr*np.sum(u_inner**2))

    u_numerical = x / np.sqrt(trapezoid(x**2, x=r_inner))

    # u_H = 2*r_inner*np.exp(-r_inner)

    plt.figure(figsize=(8,5))
    plt.plot(r_inner, u_inner, label='Analytical hydrogen 1s')
    plt.plot(r_inner, u_numerical, '--', label='Numerical orbital')
    plt.xlabel(r'$r$ ($a_0$)')
    plt.ylabel(r'$u(r)$')
    plt.title(f'Radial orbital comparison (E = {epsilon:.6f} Ha)')
    plt.legend()
    plt.grid()
    plt.savefig('Q3_4')

    #Q3.5
    # print(u_H.shape, u_inner.shape, ddu_H.shape)
    Tmat = (np.diag(np.full(N, 1.0 / dr**2))
    +np.diag(offdiag,k = 1)+np.diag(offdiag, k = -1))
    Vmat = np.diag(-Z / r_inner)

    norm = dr*np.einsum('i,i->',u_inner,u_inner)
    T_grid = dr*np.einsum('i,ij,j->',u_inner, Tmat, u_inner)
    V_grid = dr*np.einsum('i,ij,j->',u_inner, Vmat, u_inner)
    print('T_grid + V_grid =', T_grid, '+',  V_grid, '=', T_grid + V_grid)

def hydrogen_energies(r_max, N):
    # Yourcalculation fromtheprevious question goeshere.
    Z = 1
    r, dr = create_grid(r_max = r_max, N = N)        
    r_inner = r[1:-1]        
    u_H = 2.0 * r * np.exp(-r)
    u_H[0] = 0
    u_H[-1] = 0

    u_i_minus_1 = u_H[:-2] 
    u_inner = u_H[1:-1] 
    u_i_plus_1 = u_H[2:]

    ddu_H = np.zeros_like(r)
    ddu_H[1:-1] = (u_H[:-2] - 2* u_H[1:-1] + u_H[2:]) / dr**2

    diag = 1 / dr**2 - Z / r_inner
    offdiag = np.full(N-1, - 1/ (2 * dr**2))

    assert len(r_inner) == N
    assert len(diag)== N
    assert len(offdiag) == N-1

    energies, vectors = eigh_tridiagonal(
    diag, offdiag, select="i",select_range=(0,0)
    )
    epsilon=energies[0]
    x = vectors[:, 0]

    u_numerical = x / np.sqrt(trapezoid(x**2, x=r_inner))
    
    # print(u_H.shape, u_inner.shape, ddu_H.shape)
    Tmat = (np.diag(np.full(N, 1.0 / dr**2))
    +np.diag(offdiag,k = 1)+np.diag(offdiag, k = -1))
    Vmat = np.diag(-Z / r_inner)

    norm = dr*np.einsum('i,i->',u_inner,u_inner)
    T_grid = dr*np.einsum('i,ij,j->',u_inner, Tmat, u_inner)
    V_grid = dr*np.einsum('i,ij,j->',u_inner, Vmat, u_inner)
    
    return dr, epsilon, T_grid, V_grid


def Q3_6():
    r_max_values = [8, 12, 16]
    spacings = [0.1, 0.05, 0.025, 0.0125]

    errors = np.zeros((len(r_max_values), len(spacings)))

    for i, r_max in enumerate(r_max_values):
        for j, spacing in enumerate(spacings):

            N = int(r_max / spacing) - 1

            dr, epsilon, T_grid, V_grid = hydrogen_energies(
                r_max=r_max, N=N
            )

            assert np.isclose(dr, spacing), (
                f"Requested dr={spacing}, but actual dr={dr}"
            )

            errors[i, j] = abs(-0.5 - epsilon)

    df = pd.DataFrame(
        errors,
        index=r_max_values,
        columns=spacings
    )

    df.index.name = 'r_max (a0)'
    df.columns.name = 'Spacing (a0)'

    print(df.to_string(float_format=lambda x: f'{x:.8e}'))
            



if __name__ == '__main__':
    main()