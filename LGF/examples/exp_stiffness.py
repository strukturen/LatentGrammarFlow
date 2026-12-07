# Applied example: Exponential stiffness
# ======================================================================================================================
# Karin Yu, 2026
# ODE: m*u'' + c*u' + k*exp(a*t)*u = f*cos(w*t)
# Stability: True

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#print('Exponential stiffness')

t_low = 0.
t_high = 20.
# Initial conditions
y0 = [0.5, 0.8]  # [x(0), v(0)]
sampling_freq = 20 #Hz=1/s
fs = sampling_freq
case = 'specific'
# use Fourier features
FOURIER = True
ORDER = 2

# Parameters for Exponential stiffness
m = 1 #kg, mass
c = 1.2 #N/(m/s), damping coefficient
k = 3 #N/m, spring constant
f = 1.8 #N, amplitude of external force
w = 1.5 #rad/s, frequency of external force
a = 0.25

true_eq = str(m)+'*diff(diff(u,t),t)+'+str(c)+'*diff(u,t)+'+str(k)+'*exp('+str(a)+'*t)*u-'+str(f)+'*cos('+str(w)+'*t)'
force_term = str(f)+'*cos('+str(w)+'*t)'

# 1. Generate measurement data

t_span = (t_low, t_high)  # Time interval
t_val = np.linspace(*t_span, int((t_high-t_low)*sampling_freq))  # Time points to evaluate
# Sampling frequence = 15 Hz, 30s * 15/s = 450


# 1. Obtain data from MATLAB
# Load data from MATLAB

data = np.genfromtxt(example_directory+'Exp_Stiffness_MATLAB.csv', delimiter=',')
all_data = np.array(data, dtype = float)
t_csv = all_data[1:,0]
u_csv = all_data[1:,1]
du_dt_csv = all_data[1:,2]
d2u_dt2_csv = all_data[1:,3]
t_val = torch.tensor(t_csv).float().view(-1, 1)
u_val = torch.tensor(u_csv).float().view(-1, 1)
du_dt_val = torch.tensor(du_dt_csv).float().view(-1, 1)
d2u_dt2_val = torch.tensor(d2u_dt2_csv).float().view(-1, 1)

# 2. define loss for NN
NN_LOSS_DEFINED = True

T = w*2*np.pi
T_ind = int(T/(t_csv[1]-t_csv[0]))

if DATA_TYPE == 'data_noisy':
    d2u_dt2_mean = np.mean(d2u_dt2_csv, axis=0)
    d2u_dt2_std = np.sqrt(np.sum((d2u_dt2_csv - d2u_dt2_mean) ** 2 / len(t_val), axis=0))
    # measured data points
    d2u_dt2_val_noisy = torch.tensor(d2u_dt2_csv + noise_sigma * np.random.randn(*d2u_dt2_csv.shape) * d2u_dt2_std).float().view(
        -1, 1)