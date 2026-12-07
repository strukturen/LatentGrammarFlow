# This is directly taken from the GODE paper by Yu et al. 2025 titled 'Grammar-based Ordinary Differential Equation Discovery' (Link: https://doi.org/10.1016/j.ymssp.2025.113395) as well as its GitHub repository (https://github.com/ETH-IBK-SMECH/GODE).
# Some adaptations have been made
# ================================
import sympy
import symengine as spe
from utils import *
import sys
from scipy_solver_fast import *
import numpy as np

solutions_check_trivial = ['t', '-2.5*t', 'sin(3*t)', '2*cos(t/4)+t/3']
tol_check = 50
tol_trivial_DE = 0.5
k = 0
u_t = spe.symbols('u_t')
du_dt = spe.symbols('du_dt')
d2u_dt2 = spe.symbols('d2u_dt2')

@with_timeout(2)
def get_DE_loss(expr, data, t_val, ret_val = False, order = 2, SobolevLOSS = False, force = None,**kwargs):
    # DE should be normalized ahead of this function
    """if 't_tensor' in kwargs:
            t_tensor = kwargs['t_tensor']
            u_val = kwargs['u_val']
            du_dt_val = kwargs['du_dt_val']
            d2u_dt2_val = kwargs['d2u_dt2_val']
            tol_check = kwargs['tol_check']"""
    if expr.count('+') < 1 and expr.count('0') > 0:
        return 1e10
    if len(expr) == 0:
        return 1e10
    t = spe.symbols('t')
    expr_num = convert_to_numerical(expr)
    eq = spe.sympify(expr_num)
    loss = 0
    d = spe.lambdify((t, u_t, du_dt, d2u_dt2), [eq])

    if order == 1:
        input_val = np.vstack((t_val.squeeze().numpy(), data[:,0], data[:,1], np.zeros_like(data[:,0]))).T
    elif order == 2:
        input_val = np.vstack((t_val.squeeze().numpy(), data[:, 0], data[:, 1], data[:, 2])).T
    d_val = d(input_val)
    if force is not None:
        d_val = d_val - force#.detach().numpy()
    loss += np.sqrt(np.mean((d_val) ** 2))
    if loss > tol_check:
        if ret_val:
            return loss, d_val
        return loss
    elif np.isnan(loss):
        if ret_val:
            return 1e10, d_val
        return 1e10
    if ret_val:
        return loss, d_val
    return loss

@with_timeout(2)
def solve_smse_DE(expr, data, t_val, order, y0, norm_expr = None,force = None,**kwargs):
    if type(expr) != str:
        expr = str(expr)
    if len(expr) == 0:
        return 1e10
    fs = 1/(t_val[1].item() - t_val[0].item())
    # currently solve_ode cannot solve all implicit equations but might still yield seem successful --> treat all as implicit
    # for B3
    sol = solve_implicit_ode(expr,t_val, y0=y0, order=order, CHECK_SUCCESS=False, force = force)
    loss = 0
    #added relative mean squared error
    loss += np.mean((sol[1] - data[:,0]) ** 2)/np.mean((data[:,0])**2) # u
    loss += np.mean((sol[2] - data[:,1]) ** 2)/np.mean((data[:,1])**2)  # du/dt
    if order == 2:
        loss += np.mean((sol[3] - data[:,2]) ** 2)/np.mean((data[:,2])**2)  # d2u/dt2
    return loss

# complexity function
weights = {
    "constant": 1,   # Weight for constants
    "variable": 1,   # Weight for variables
    "operation": 1,  # Weight for operations
}
def compute_complexity(expr):
    if expr.is_Atom:  # Leaf nodes
        if expr.is_Number:
            return weights["constant"]
        elif expr.is_Symbol:
            return weights["variable"]
    # Operations or composite expressions
    return weights["operation"] + sum(compute_complexity(arg) for arg in expr.args)

### Functions for assessing stability
# Uses LYAPUNOV'S INDIRECT METHOD (Linearization Theorem) if not dependent on t (autonomous)
# else testing decay and boundedness numerically
def ode_to_state_space(ode_eq, u_func, t_sym):
    # determine order n of the ODE with respect to u
    n = sympy.ode_order(ode_eq.lhs, u_func)
    if n is None or n < 1:
        raise ValueError("Could not determine ODE order, or order < 1.")
    # Create symbolic state variables y = [u1, u2, ..., un]
    y = sympy.symbols(f'u1:{n + 1}', real=True)
    # Substitute u, u', ..., u^(n-1) with u1,...,un
    #if u_func in ode_eq.rhs.free_symbols:
    subs_map = {u_func: y[0]}
    #else:
    #    subs_map = {}
    for k in range(1, n):
        subs_map[sympy.diff(u_func, t_sym, k)] = y[k]
    # Highest derivative RHS (we assume ode is u^(n) = RHS)
    rhs_n = ode_eq.rhs.subs(subs_map)
    # Build state-space vector field
    f_list = []
    for k in range(n - 1):
        f_list.append(y[k + 1])  # u1' = u2, u2' = u3, ...
    f_list.append(rhs_n)  # un' = RHS
    X = sympy.Matrix(y)  # state vector
    f = sympy.Matrix(f_list)  # vector field
    return X, f

def find_equilibria(f_vec, X_vec, params=None):
    """
    Solve f(X) = 0 for equilibria.
    """
    f_sub = f_vec
    if params is not None:
        f_sub = f_sub.subs(params)
    sol = sympy.solve(list(f_sub), list(X_vec), dict=True)
    equilibria = []
    for s in sol:
        # Check with Eleni for missing symbols
        for x in list(X_vec):
            if not x in s:
                s[x] = 0.0
        eq = sympy.Matrix([s[var] for var in X_vec])
        equilibria.append(eq)
    return equilibria

def jacobian_matrix(f_vec, X_vec):
    return f_vec.jacobian(X_vec)

def classify_equilibrium(J_sym, X_vec, eq_point, params=None, simplify_eigs=True):
    J_sub = J_sym
    if params is not None:
        J_sub = J_sub.subs(params)
    J_at_eq = J_sub.subs({var: val for var, val in zip(X_vec, eq_point)})
    eigen_dict = J_at_eq.eigenvals()
    eigvals = []
    for ev, mult in eigen_dict.items():
        if simplify_eigs:
            ev = sympy.simplify(ev)
        eigvals.extend([ev] * mult)
    real_parts = [sympy.re(ev) for ev in eigvals]
    try:
        if all(r < 0 for r in real_parts):
            stability = 1  # "Asymptotically stable (all Re(λ) < 0)"
        elif any(r > 0 for r in real_parts):
            stability = 0  # "Unstable (at least one Re(λ) > 0)"
        else:
            print('Inconclusive stability')
            stability = 0.5  # "Marginal / inconclusive (Re(λ) = 0)"
        return eigvals, stability, J_at_eq
    except:
        raise ValueError('Failed stability analysis', real_parts)

def is_autonomous(f_vec, t_sym):
    """Autonomous iff the vector field has NO explicit dependence on time."""
    return not f_vec.has(t_sym)

def make_A_of_t(J_sym, X_vec, t_sym, params=None):
    """
    Build the time-varying Jacobian A(t) = ∂f/∂X evaluated at X=0.
    For homogeneous systems, stability of the zero solution is determined locally by:
        δX' = A(t) δX
    where A(t) = J(0,t).
    """
    J_sub = J_sym if params is None else J_sym.subs(params)
    zero_map = {xi: 0 for xi in X_vec}
    A_t = sympy.simplify(J_sub.subs(zero_map))
    return A_t

def ltv_state_transition_norm(A_t_sym, t_sym, t0, t1, dt):
    """
    Numerically approximate the state transition matrix Phi(t1,t0) for:
        Phi' = A(t) Phi,  Phi(t0)=I
    using a simple RK4 integrator on the matrix ODE.

    Returns:
        Phi (numpy array), and its induced 2-norm.
    """
    n = int(A_t_sym.shape[0])

    # Lambdify A(t) to numpy
    A_func = sympy.lambdify(t_sym, A_t_sym, modules="numpy")

    # RK4 on matrix differential equation
    Phi = np.eye(n, dtype=float)

    ts = np.arange(t0, t1, dt)
    for ti in ts:
        A1 = np.array(A_func(ti), dtype=float)
        k1 = A1 @ Phi

        A2 = np.array(A_func(ti + 0.5*dt), dtype=float)
        k2 = A2 @ (Phi + 0.5*dt*k1)

        A3 = np.array(A_func(ti + 0.5*dt), dtype=float)
        k3 = A3 @ (Phi + 0.5*dt*k2)

        A4 = np.array(A_func(ti + dt), dtype=float)
        k4 = A4 @ (Phi + dt*k3)

        Phi = Phi + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    # 2-norm (spectral norm)
    norm2 = np.linalg.norm(Phi, 2)
    return Phi, norm2

def classify_ltv_zero_solution(A_t_sym, t_sym, t0, t1, dt,
                              decay_threshold=0.3, growth_threshold=3.0):
    """
    Heuristic classification of local stability of the zero solution for LTV systems.

    We compute ||Phi(t1,t0)||:
      - If it is small -> suggests decay over [t0,t1]
      - If it is large -> suggests growth over [t0,t1]
      - Otherwise -> bounded/uncertain (needs longer horizon or stronger criteria)

    NOTE:
    This is a NUMERICAL INDICATOR, not a formal proof.
    """
    Phi, norm2 = ltv_state_transition_norm(A_t_sym, t_sym, t0, t1, dt)

    if norm2 < decay_threshold:
        label = f"Numerically decaying over [{t0},{t1}] (||Phi||₂={norm2:.3g})"
        stability = True
    elif norm2 > growth_threshold:
        label = f"Numerically growing over [{t0},{t1}] (||Phi||₂={norm2:.3g})"
        stability = False
    else:
        label = f"Numerically bounded/uncertain over [{t0},{t1}] (||Phi||₂={norm2:.3g})"
        stability = False

    return label, stability, Phi, norm2

@with_timeout(2)
def check_stability(ode_str, order, param_values=None, t0 = 0.0, t1 = 10.0, dt = 0.01, decay_threshold = 0.3, growth_threshold = 3.0):
    t = sympy.symbols('t', real=True)
    u = sympy.Function('u')(t)
    ode = get_sympy_Eq(ode_str, order, u, t)
    # Get state space version
    try:
        X, f = ode_to_state_space(ode, u, t)
        f = f if not param_values else f.subs(param_values)
        # Check autonomy (no t term)
        auto = is_autonomous(f, t)
    except:
        #print('Failed 1')
        return False
    # Jacobian
    J = jacobian_matrix(f, X)
    if auto: #autonomy
        # Get Equilibria
        equilibria = find_equilibria(f, X, params=param_values)
        if not equilibria:
            # print('No equilibria')
            return False
        # Check stability at each equilibrium point
        for eq in equilibria:
            try:
                eigvals, stability, J_at_eq = classify_equilibrium(J, X, eq, params=param_values)
            except Exception as e:
                #print('Failed 2:')#, e)
                return False
            if stability == 1:
                continue
            else:
                #print('False stability', eigvals)
                return False
    else:
        try:
            A_t = make_A_of_t(J, X, t, params=param_values)
            label, stability, Phi, norm2 = classify_ltv_zero_solution(
                A_t, t, t0, t1, dt,
                decay_threshold=decay_threshold,
                growth_threshold=growth_threshold
            )
        except Exception as e:
            #print('Failed 3:')#, e)  # , e)
            return False
        #print(label)
    return True

def get_sympy_Eq(ode_str, order,u_func, t):
    if order == 1:
        eq1 = sympy.diff(u_func, t)
        eq_ = 'du_dt'
    elif order == 2:
        eq1 = sympy.diff(u_func, t,2)
        eq_ = 'd2u_dt2'
    ode_str = convert_to_numerical(ode_str)
    eq2_ = normalize_expr(spe.sympify(ode_str).expand())-spe.sympify(eq_)
    eq2_sym = convert_to_symbolic(-1*eq2_)
    eq2 = sympy.sympify(eq2_sym, locals = {'u': u_func, 't': t})
    return sympy.Eq(eq1,eq2)#, u_func, t


