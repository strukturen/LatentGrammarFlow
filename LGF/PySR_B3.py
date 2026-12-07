import sys
import symengine as spe
import torch
from pysr import PySRRegressor
from utils import *
import pickle
import csv

random_seed = 0
torch.manual_seed(random_seed)

DATA_TYPE = 'data_noisy'
t = spe.symbols('t')
exec(open("scipy_solver_fast.py").read())

NN_LOSS_DEFINED = False
NN_3 = False # Use three NN instead of one

if DATA_TYPE == 'data':
    noise_sigma = 0
elif DATA_TYPE == 'data_noisy':
    print('Noisy case')
    noise_sigma = 0.05

model = PySRRegressor(
    # 20, 20, 30 for B2 and 60, 20, 30 for B3
    niterations=60,  # < Increase me for better results
    populations = 20,
    population_size=30,
    ncycles_per_iteration = 500,
    binary_operators=["+", "*", "/", "-", "^"],
    unary_operators=[
        "cos",
        "exp",
        "sin",
        "log",
        # ^ Custom operator (julia syntax)
    ],
    model_selection='best',
    extra_sympy_mappings={"inv": lambda x: 1 / x},
    # ^ Define operator for SymPy as well
    elementwise_loss="loss(prediction, target) = (target-prediction)^2",
    # ^ Custom loss function (julia syntax)
    #denoise = True, # denoise can fuck up results!
)

def main(t_val, u_val, du_dt_NN, d2u_dt2_NN=None):
    if d2u_dt2_NN is None:
        X = np.vstack((t_val, u_val)).T #np.expand_dims(t_val, axis = 1) for B2; t_val.detach().numpy() for B3
        y = du_dt_NN
    else:
        X = np.vstack((t_val, u_val, du_dt_NN)).T #np.expand_dims(t_val, axis = 1) for B2; t_val.detach().numpy() for B3
        y = d2u_dt2_NN
    model.fit(X, y)
    loss = model.get_best().loss
    eq = model.get_best().equation.replace('x0', 't')
    eq = eq.replace('x1', 'u')
    if d2u_dt2_NN is not None:
        eq = eq.replace('x2', 'diff(u,t)')
    return eq, loss

if __name__ == '__main__':
    for i in range(1,2): # choose index
        case = str(i)
        # benchmark 3
        example_directory = 'examples/'
        file_name = 'vanderpol_oscillator2'
        exec(open(example_directory + file_name + '.py').read())
        with open(example_directory + 'data_' + file_name + '.pkl', 'rb') as f:
            data = pickle.load(f)
        t_val = t_val.squeeze().numpy()
        t = spe.symbols('t')
        filename =  'outputs/Output_pySR_'+file_name+'_best.csv'
        with open(filename, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Predicted solution', 'Loss'])
            for _ in range(5):
                if ORDER == 1:
                    eq, loss = main(t_val, data[:,0], data[:,1])
                else:
                    eq, loss = main(t_val, data[:,0], data[:,1], data[:,2])
                csvwriter.writerow([eq, loss])
