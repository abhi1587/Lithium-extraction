#!/usr/bin/env python3
"""
Neural Network Surrogate for CO2 Plasma Boundary Conditions
=============================================================

PRIMARY PURPOSE (per Argo guidance — Level A, Highest Priority):
  The MOOSE bed model needs boundary conditions from the plasma:
    - Heat flux q [W/m2] at bed surface
    - Reactive species fluxes: Gamma_CO, Gamma_O [mol/(m2*s)]
    - Gas temperature T_gas [K] at surface

  This NN learns the mapping:
    (power, pressure, flow_rate, electrode_gap, gas_composition)
    → (q_heat, Gamma_CO, Gamma_O, T_surface)

  Trained from: external plasma simulations (COMSOL, ZDPlasKin, etc.)
  or experimental measurements (OES, thermocouples, mass spec).

SECONDARY PURPOSE (for Phase III full plasma model):
  Replace expensive LTE composition + Chapman-Enskog transport property
  calculations with a fast neural network for internal MOOSE material
  evaluation. In MOOSE, called via LibtorchArtificialNeuralNetMaterial.

PROPERTIES PREDICTED (secondary mode):
  Given T (temperature) and P (pressure):
  → sigma (electrical conductivity)
  → kappa (thermal conductivity)
  → mu (dynamic viscosity)
  → rho (density)
  → Cp (specific heat)
  → eps_net (net emission coefficient)
  → Species mole fractions: CO2, CO, O2, O, C, e-, CO+, O+, C+

TRAINING DATA:
  Generated from Cantera (NASA CEA) or dedicated LTE solvers
  (e.g., MUTATION++, PLASIMO, or custom Gibbs minimization)

AI ACCELERATION FACTOR: ~1000x per evaluation vs. full LTE solve

USE CASE (from Argo):
  "You want to scan 10,000 operating conditions to maximize Li conversion.
   Use a surrogate instead of full plasma simulation."
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path


class PlasmaPropertyNetwork(nn.Module):
    """
    Deep neural network for CO2 plasma properties.

    Architecture chosen based on the physics:
    - Input: [T, P] (or [T, P, x_additive] for mixed plasmas)
    - Hidden: 5 layers × 128 neurons with residual connections
    - Output: 15 properties (log-scaled where appropriate)

    Key design choices:
    - GELU activation (smooth, good for physical properties)
    - Residual connections (properties vary over many orders of magnitude)
    - Log-space outputs for σ, ε_net (span 10+ orders of magnitude)
    - Softmax constraint on species fractions (sum to 1)
    """

    def __init__(self, n_inputs=2, n_transport=6, n_species=9):
        super().__init__()
        self.n_transport = n_transport
        self.n_species = n_species
        hidden = 128

        # Input normalization
        self.input_norm = nn.BatchNorm1d(n_inputs)

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(n_inputs, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

        # Residual block
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

        # Transport property head
        self.transport_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, n_transport),
        )

        # Species fraction head (with softmax constraint)
        self.species_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, n_species),
        )

    def forward(self, x):
        x = self.input_norm(x)
        h = self.trunk(x)
        h = h + self.res_block(h)  # Residual connection

        # Transport properties (some in log space)
        transport = self.transport_head(h)

        # Species fractions (constrained to sum to 1)
        species_logits = self.species_head(h)
        species = torch.softmax(species_logits, dim=-1)

        return transport, species


def generate_training_data(n_samples=50000):
    """
    Generate training data using LTE equilibrium calculations.

    In practice, you would use:
    - Cantera with NASA CEA thermodynamic data
    - MUTATION++ library
    - Custom Gibbs free energy minimization

    Here we use simplified analytical approximations for demonstration.
    """
    # Temperature range: 300 K to 25,000 K (log-uniform sampling)
    T = np.exp(np.random.uniform(np.log(300), np.log(25000), n_samples))
    # Pressure range: 0.1 to 10 atm
    P = np.exp(np.random.uniform(np.log(0.1), np.log(10), n_samples))

    inputs = np.column_stack([T, P])

    # --- Simplified property models (replace with real LTE data) ---

    # Electrical conductivity [S/m]
    sigma = 1e-10 + 12000 * np.exp(-50000 / T) / (1 + np.exp(-50000 / T))

    # Thermal conductivity [W/(m·K)]
    k_trans = 0.015 * (T / 300) ** 0.7
    k_react_co2 = 5.0 * np.exp(-((T - 3500) ** 2) / (500 ** 2))  # CO2 dissociation peak
    k_react_ion = 8.0 * np.exp(-((T - 14000) ** 2) / (2000 ** 2))  # Ionization peak
    kappa = k_trans + k_react_co2 + k_react_ion

    # Viscosity [Pa·s]
    mu = 1.5e-5 * (T / 300) ** 0.7 / (1 + (T / 12000) ** 2)

    # Density [kg/m³] (ideal gas, effective molecular weight changes with T)
    M_eff = 44 / (1 + 0.5 * np.exp(-30000 / T))  # CO2→CO+O reduces M_eff
    rho = P * 101325 * M_eff * 1e-3 / (8.314 * T)

    # Specific heat [J/(kg·K)]
    cp = 840 + 4000 * np.exp(-((T - 3500) ** 2) / (400 ** 2)) + \
         3000 * np.exp(-((T - 14000) ** 2) / (1500 ** 2))

    # Net emission coefficient [W/(m³·sr)]
    eps_net = 1e-5 * T ** 4 * np.exp(-30000 / T)

    transport = np.column_stack([
        np.log10(sigma + 1e-15),  # Log scale
        kappa,
        mu * 1e5,                  # Scale for training stability
        rho,
        cp / 1000,                 # Scale
        np.log10(eps_net + 1e-10),  # Log scale
    ])

    # Species fractions (simplified)
    x_CO2 = np.exp(-T / 3500)
    x_CO = (1 - x_CO2) * np.exp(-T / 8000) * 0.7
    x_O2 = (1 - x_CO2) * np.exp(-T / 6000) * 0.15
    x_O = (1 - x_CO2 - x_CO - x_O2) * np.exp(-T / 10000) * 0.5
    x_C = (1 - x_CO2) * 0.02
    x_e = 1e-10 + 0.1 * np.exp(-60000 / T)
    x_CO_plus = x_e * 0.3
    x_O_plus = x_e * 0.5
    x_C_plus = x_e * 0.2

    total = x_CO2 + x_CO + x_O2 + x_O + x_C + x_e + x_CO_plus + x_O_plus + x_C_plus
    species = np.column_stack([
        x_CO2, x_CO, x_O2, x_O, x_C, x_e, x_CO_plus, x_O_plus, x_C_plus
    ]) / total[:, np.newaxis]

    return inputs, transport, species


def train_model(epochs=500, lr=1e-3, batch_size=512):
    """Train the plasma property neural network."""

    print("Generating training data...")
    inputs, transport, species = generate_training_data(50000)

    # Split
    n_train = int(0.8 * len(inputs))
    X_train = torch.FloatTensor(inputs[:n_train])
    X_val = torch.FloatTensor(inputs[n_train:])
    y_trans_train = torch.FloatTensor(transport[:n_train])
    y_trans_val = torch.FloatTensor(transport[n_train:])
    y_spec_train = torch.FloatTensor(species[:n_train])
    y_spec_val = torch.FloatTensor(species[n_train:])

    train_ds = TensorDataset(X_train, y_trans_train, y_spec_train)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = PlasmaPropertyNetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_b, y_t_b, y_s_b in train_dl:
            pred_t, pred_s = model(X_b)

            loss_transport = nn.MSELoss()(pred_t, y_t_b)
            loss_species = nn.KLDivLoss(reduction='batchmean')(
                torch.log(pred_s + 1e-10), y_s_b
            )
            loss = loss_transport + 0.1 * loss_species

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred_t, pred_s = model(X_val)
                val_loss = nn.MSELoss()(pred_t, y_trans_val).item()

            print(f"Epoch {epoch:4d} | Train: {train_loss/len(train_dl):.6f} | "
                  f"Val: {val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), 'best_plasma_nn.pt')

    # Export to TorchScript for MOOSE integration
    model.load_state_dict(torch.load('best_plasma_nn.pt'))
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save('plasma_properties_surrogate.pt')
    print(f"\nModel saved. Best validation loss: {best_val_loss:.6f}")
    print("TorchScript model exported: plasma_properties_surrogate.pt")

    return model


def export_to_moose_format(model):
    """
    Export NN weights in a format readable by MOOSE's
    LibtorchArtificialNeuralNet material or custom UserObject.

    MOOSE integration options:
    1. LibtorchArtificialNeuralNetMaterial (built-in, if MOOSE compiled with libtorch)
    2. Custom StochasticTools surrogate
    3. Python-based UserObject via pybind11
    """
    # Option 1: TorchScript (preferred)
    traced = torch.jit.trace(model, torch.randn(1, 2))
    traced.save('plasma_nn_traced.pt')

    # Option 2: Export weights as text for custom C++ reader
    with open('plasma_nn_weights.txt', 'w') as f:
        for name, param in model.named_parameters():
            f.write(f"# {name} shape={list(param.shape)}\n")
            np.savetxt(f, param.detach().numpy().reshape(-1, 1), fmt='%.8e')
            f.write('\n')

    print("Exported for MOOSE integration.")


if __name__ == '__main__':
    model = train_model(epochs=200)
    export_to_moose_format(model)
