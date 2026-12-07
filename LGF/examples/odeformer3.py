# Example from ODEBench from ODEFormer
# ======================================================================================================================
# Karin Yu, 2024
# Discover equation

true_eq = '-diff(u,t)+0.79*u-0.79/74.3*u**2'
t_low = 0.5
t_high = 25.
ORDER = 1
y0 = [7.3] #21.0
FOURIER = False
fs = 5