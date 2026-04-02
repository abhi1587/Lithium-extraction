#!/usr/bin/env python3
"""
Physics-Informed Neural Network (PINN) Digital Twin
=====================================================
(Level G in AI hierarchy — Phase III, after mechanism is validated)

PURPOSE (per Argo guidance):
  Build a real-time digital twin of the CO2 plasma reactor that:
  1. Predicts temperature, species, and Li recovery in milliseconds
  2. Respects governing PDEs (energy, species, momentum)
  3. Can assimilate real-time sensor data (thermocouples, OES)
  4. Enables real-time process control & optimization

NOTE: This is an ADVANCED tool. Use only after:
  - Phase I model (pellet_1d.i) is validated
  - Kinetic parameters are calibrated (bayesian_calibration.py)
  - Sufficient MOOSE training data has been generated

ARCHITECTURE:
  Modified DeepONet (Deep Operator Network):
  - Branch net: Encodes operating conditions (current, flow, pressure, time)
  - Trunk net: Encodes spatial coordinates (r, z)
  - Output: Field quantities (T, Y_CO2, Y_CO, Y_Li, ...)

PHYSICS LOSSES:
  1. Energy PDE residual: ρCp(∂T/∂t + v·∇T) = ∇·(k∇T) + Q_joule - Q_rad
  2. Species PDE residual: ∂Y_i/∂t + v·∇Y_i = ∇·(D∇Y_i) + ω_i
  3. Boundary conditions (electrode T, inlet composition, wall cooling)
  4. Conservation laws (mass, energy balance)

TRAINING STRATEGY:
  - Phase 1: Pretrain on MOOSE simulation data (supervised)
  - Phase 2: Fine-tune with physics losses (PINN)
  - Phase 3: Online adaptation with sensor data (transfer learning)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
from typing import Tuple, Dict


class BranchNet(nn.Module):
    """Encodes operating conditions into a latent representation."""

    def __init__(self, n_params=6, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_params, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, params):
        return self.net(params)


class TrunkNet(nn.Module):
    """Encodes spatial-temporal coordinates (r, z, t)."""

    def __init__(self, n_coords=3, latent_dim=128):
        super().__init__()

        # Fourier feature encoding for better high-frequency learning
        self.n_fourier = 32
        self.B = nn.Parameter(
            torch.randn(n_coords, self.n_fourier) * 2.0,
            requires_grad=False
        )

        input_dim = 2 * self.n_fourier  # sin + cos features

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, coords):
        # Fourier feature mapping
        proj = coords @ self.B  # [batch, n_fourier]
        features = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(features)


class PlasmaDigitalTwin(nn.Module):
    """
    DeepONet-based digital twin for the CO2 plasma reactor.

    Given operating conditions (branch) and spatial-temporal location (trunk),
    predicts all field quantities simultaneously.
    """

    def __init__(self, n_params=6, n_outputs=8, latent_dim=128):
        """
        n_params: [arc_current, co2_flow, gap, pressure, particle_size, bed_porosity]
        n_outputs: [T, Y_CO2, Y_CO, Y_O, Y_Li, phi_liquid, C_Li2O, joule_heating]
        """
        super().__init__()

        self.branch = BranchNet(n_params, latent_dim)
        self.trunk = TrunkNet(3, latent_dim)  # r, z, t

        # Output heads (separate for different physics)
        self.thermal_head = nn.Linear(latent_dim, 1)    # Temperature
        self.species_head = nn.Linear(latent_dim, 4)    # Y_CO2, Y_CO, Y_O, Y_Li
        self.phase_head = nn.Linear(latent_dim, 1)      # phi_liquid
        self.chemistry_head = nn.Linear(latent_dim, 1)  # C_Li2O
        self.em_head = nn.Linear(latent_dim, 1)         # Joule heating

        self.n_outputs = n_outputs

    def forward(self, params, coords):
        """
        params: [batch, 6] — operating conditions
        coords: [batch, 3] — (r, z, t)
        Returns: [batch, 8] — field quantities
        """
        b = self.branch(params)   # [batch, latent_dim]
        t = self.trunk(coords)    # [batch, latent_dim]

        # DeepONet: element-wise product of branch and trunk
        combined = b * t  # [batch, latent_dim]

        # Multi-head output
        T = self.thermal_head(combined)         # [batch, 1]
        species = self.species_head(combined)   # [batch, 4]
        phi = self.phase_head(combined)         # [batch, 1]
        C_li2o = self.chemistry_head(combined)  # [batch, 1]
        Q_j = self.em_head(combined)            # [batch, 1]

        return torch.cat([T, species, phi, C_li2o, Q_j], dim=-1)

    def predict_temperature(self, params, coords):
        """Get temperature with automatic differentiation enabled."""
        coords.requires_grad_(True)
        output = self.forward(params, coords)
        return output[:, 0:1], coords

    def compute_physics_residual(self, params, coords) -> Dict[str, torch.Tensor]:
        """
        Compute PDE residuals for physics-informed training.
        This is the core PINN component.
        """
        coords.requires_grad_(True)
        output = self.forward(params, coords)

        T = output[:, 0:1]
        Y_CO2 = output[:, 1:2]
        Y_CO = output[:, 2:3]
        r = coords[:, 0:1]
        z = coords[:, 1:2]
        t = coords[:, 2:3]

        # ---- Temperature PDE residual ----
        # ρCp(∂T/∂t + vr∂T/∂r + vz∂T/∂z) = (1/r)∂/∂r(r·k·∂T/∂r) + ∂/∂z(k·∂T/∂z) + Q

        # Compute gradients
        dT_dt = grad(T, t, grad_outputs=torch.ones_like(T),
                      create_graph=True, retain_graph=True)[0]
        dT_dr = grad(T, r, grad_outputs=torch.ones_like(T),
                      create_graph=True, retain_graph=True)[0]
        dT_dz = grad(T, z, grad_outputs=torch.ones_like(T),
                      create_graph=True, retain_graph=True)[0]
        d2T_dr2 = grad(dT_dr, r, grad_outputs=torch.ones_like(dT_dr),
                        create_graph=True, retain_graph=True)[0]
        d2T_dz2 = grad(dT_dz, z, grad_outputs=torch.ones_like(dT_dz),
                        create_graph=True, retain_graph=True)[0]

        # Axisymmetric Laplacian: ∇²T = ∂²T/∂r² + (1/r)∂T/∂r + ∂²T/∂z²
        laplacian_T = d2T_dr2 + dT_dr / (r + 1e-8) + d2T_dz2

        # Simplified residual (assuming small velocity, dominant conduction)
        # Full version would include convection terms
        rho_cp = 1e6  # Approximate ρCp
        k = 2.0       # Approximate thermal conductivity
        Q_joule = output[:, 7:8]  # Predicted Joule heating

        energy_residual = rho_cp * dT_dt - k * laplacian_T - Q_joule

        # ---- Species transport residual ----
        # ∂Y_CO2/∂t = D∇²Y_CO2 - R_CO2(T)
        dY_dt = grad(Y_CO2, t, grad_outputs=torch.ones_like(Y_CO2),
                      create_graph=True, retain_graph=True)[0]
        dY_dr = grad(Y_CO2, r, grad_outputs=torch.ones_like(Y_CO2),
                      create_graph=True, retain_graph=True)[0]
        dY_dz = grad(Y_CO2, z, grad_outputs=torch.ones_like(Y_CO2),
                      create_graph=True, retain_graph=True)[0]
        d2Y_dr2 = grad(dY_dr, r, grad_outputs=torch.ones_like(dY_dr),
                        create_graph=True, retain_graph=True)[0]
        d2Y_dz2 = grad(dY_dz, z, grad_outputs=torch.ones_like(dY_dz),
                        create_graph=True, retain_graph=True)[0]

        D = 1e-4
        # Arrhenius reaction rate for CO2 dissociation
        R_co2 = 6.9e14 * torch.exp(-52000 / (8.314 * T)) * Y_CO2

        species_residual = dY_dt - D * (d2Y_dr2 + dY_dr/(r+1e-8) + d2Y_dz2) + R_co2

        # ---- Conservation residuals ----
        # Species mass fractions should sum to ~1
        Y_sum = output[:, 1:5].sum(dim=1, keepdim=True)
        conservation_residual = Y_sum - 1.0

        return {
            'energy': energy_residual,
            'species': species_residual,
            'conservation': conservation_residual,
        }


class PINNTrainer:
    """
    Training pipeline for the PINN digital twin.

    Three-phase training:
    1. Supervised pretraining on MOOSE data
    2. Physics-informed fine-tuning
    3. Online adaptation with sensor data
    """

    def __init__(self, model: PlasmaDigitalTwin, device='cpu'):
        self.model = model.to(device)
        self.device = device

    def load_moose_data(self, data_dir: str) -> Tuple[torch.Tensor, ...]:
        """
        Load MOOSE simulation results (Exodus → NumPy → Tensor).

        Expected format: Multiple simulations at different operating conditions,
        each producing field data at (r, z, t) points.
        """
        # In practice, use netCDF4/Exodus reader
        # Here: placeholder for demonstration
        print(f"Loading MOOSE data from {data_dir}...")

        n_sims = 50        # Number of different operating conditions
        n_points = 5000    # Spatial points per simulation
        n_times = 100      # Time steps

        # Generate synthetic training data (replace with real MOOSE output)
        params_all = []
        coords_all = []
        fields_all = []

        for sim in range(n_sims):
            # Random operating conditions
            p = torch.tensor([
                np.random.uniform(50, 500),     # arc current
                np.random.uniform(5, 50),       # CO2 flow
                np.random.uniform(20, 80),      # gap
                np.random.uniform(0.5, 3.0),    # pressure
                np.random.uniform(10, 500),     # particle size
                np.random.uniform(0.3, 0.6),    # porosity
            ], dtype=torch.float32)

            for t_idx in range(n_times):
                t = t_idx / n_times * 600  # 0 to 600 seconds

                for pt in range(n_points):
                    r = np.random.uniform(0, 0.05)
                    z = np.random.uniform(0, 0.12)

                    params_all.append(p)
                    coords_all.append(torch.tensor([r, z, t], dtype=torch.float32))

                    # Synthetic field values (replace with MOOSE data)
                    T = 300 + 10000 * np.exp(-(r**2 + (z-0.08)**2) / 0.01) * \
                        (1 - np.exp(-t/60)) * p[0].item()/500
                    fields_all.append(torch.tensor([
                        T,                              # Temperature
                        np.exp(-T/3500),               # Y_CO2
                        (1-np.exp(-T/3500))*0.7,       # Y_CO
                        (1-np.exp(-T/3500))*0.15,      # Y_O
                        max(0, (T-1342)/5000 * 0.1),   # Y_Li
                        min(1, max(0, (T-1100)/300)),   # phi_liquid
                        5000 * np.exp(-T/2000),         # C_Li2O
                        1e6 * np.exp(-50000/max(T,300)),# Q_joule
                    ], dtype=torch.float32))

        # Only use a subset for memory
        n_total = min(len(params_all), 500000)
        indices = np.random.choice(len(params_all), n_total, replace=False)

        params_t = torch.stack([params_all[i] for i in indices])
        coords_t = torch.stack([coords_all[i] for i in indices])
        fields_t = torch.stack([fields_all[i] for i in indices])

        return params_t, coords_t, fields_t

    def train_supervised(self, params, coords, fields,
                          epochs=200, lr=1e-3, batch_size=4096):
        """Phase 1: Supervised pretraining on MOOSE data."""

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

        dataset = torch.utils.data.TensorDataset(params, coords, fields)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                              shuffle=True)

        print("\n--- Phase 1: Supervised Pretraining ---")
        for epoch in range(epochs):
            total_loss = 0
            for p_batch, c_batch, f_batch in loader:
                p_batch = p_batch.to(self.device)
                c_batch = c_batch.to(self.device)
                f_batch = f_batch.to(self.device)

                pred = self.model(p_batch, c_batch)

                # Weighted MSE loss (temperature has different scale than fractions)
                weights = torch.tensor([1e-8, 1, 1, 1, 10, 1, 1e-6, 1e-12],
                                       device=self.device)
                loss = (weights * (pred - f_batch)**2).mean()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()

            scheduler.step()

            if epoch % 20 == 0:
                print(f"Epoch {epoch:4d} | Loss: {total_loss/len(loader):.6e}")

    def train_physics_informed(self, params_colloc, coords_colloc,
                                epochs=100, lr=1e-4, batch_size=2048):
        """
        Phase 2: Physics-informed fine-tuning.

        Uses PDE residuals as additional loss terms at collocation points.
        No labeled data needed for these points — pure physics supervision.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        print("\n--- Phase 2: Physics-Informed Fine-Tuning ---")
        for epoch in range(epochs):
            # Sample random collocation points
            idx = np.random.choice(len(params_colloc), batch_size)
            p = params_colloc[idx].to(self.device)
            c = coords_colloc[idx].to(self.device)

            # Compute PDE residuals
            residuals = self.model.compute_physics_residual(p, c)

            loss_energy = residuals['energy'].pow(2).mean()
            loss_species = residuals['species'].pow(2).mean()
            loss_conserv = residuals['conservation'].pow(2).mean()

            # Weighted physics loss
            loss = 1e-6 * loss_energy + loss_species + 10 * loss_conserv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0:
                print(f"Epoch {epoch:4d} | Energy: {loss_energy:.4e} | "
                      f"Species: {loss_species:.4e} | Conserv: {loss_conserv:.4e}")

    def online_adaptation(self, sensor_data: Dict[str, torch.Tensor],
                           n_steps=50, lr=1e-5):
        """
        Phase 3: Online adaptation with real sensor data.

        Assimilates data from:
        - Thermocouples (bed temperature at known locations)
        - Optical Emission Spectroscopy (plasma temperature, species)
        - Mass spectrometer (exhaust gas composition, Li vapor)

        Only fine-tunes last few layers to prevent catastrophic forgetting.
        """
        print("\n--- Phase 3: Online Sensor Assimilation ---")

        # Freeze most of the network, only adapt output heads
        for param in self.model.branch.parameters():
            param.requires_grad = False
        for param in self.model.trunk.parameters():
            param.requires_grad = False

        # Only train output heads
        trainable = list(self.model.thermal_head.parameters()) + \
                    list(self.model.species_head.parameters())
        optimizer = torch.optim.Adam(trainable, lr=lr)

        for step in range(n_steps):
            loss = 0

            # Thermocouple data
            if 'thermocouple' in sensor_data:
                tc = sensor_data['thermocouple']
                pred = self.model(tc['params'], tc['coords'])
                loss += nn.MSELoss()(pred[:, 0], tc['temperature']) * 1e-6

            # OES data (plasma temperature)
            if 'oes' in sensor_data:
                oes = sensor_data['oes']
                pred = self.model(oes['params'], oes['coords'])
                loss += nn.MSELoss()(pred[:, 0], oes['temperature']) * 1e-6

            # Mass spec data (species at outlet)
            if 'mass_spec' in sensor_data:
                ms = sensor_data['mass_spec']
                pred = self.model(ms['params'], ms['coords'])
                loss += nn.MSELoss()(pred[:, 1:5], ms['species'])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0:
                print(f"Adaptation step {step}: loss = {loss.item():.6e}")

        # Unfreeze for future training
        for param in self.model.parameters():
            param.requires_grad = True


def build_and_train_digital_twin():
    """Complete pipeline to build the digital twin."""

    model = PlasmaDigitalTwin(n_params=6, n_outputs=8, latent_dim=128)
    trainer = PINNTrainer(model)

    # Phase 1: Load MOOSE data and pretrain
    params, coords, fields = trainer.load_moose_data('../full_coupled/')
    trainer.train_supervised(params, coords, fields, epochs=100)

    # Phase 2: Physics-informed refinement
    # Generate collocation points throughout the domain
    n_colloc = 100000
    colloc_params = torch.rand(n_colloc, 6)
    colloc_params[:, 0] = colloc_params[:, 0] * 450 + 50    # Current
    colloc_params[:, 1] = colloc_params[:, 1] * 45 + 5      # Flow
    colloc_params[:, 2] = colloc_params[:, 2] * 60 + 20     # Gap
    colloc_params[:, 3] = colloc_params[:, 3] * 2.5 + 0.5   # Pressure
    colloc_params[:, 4] = colloc_params[:, 4] * 490 + 10    # Particle size
    colloc_params[:, 5] = colloc_params[:, 5] * 0.3 + 0.3   # Porosity

    colloc_coords = torch.rand(n_colloc, 3)
    colloc_coords[:, 0] *= 0.05     # r
    colloc_coords[:, 1] *= 0.12     # z
    colloc_coords[:, 2] *= 600      # t

    trainer.train_physics_informed(colloc_params, colloc_coords, epochs=50)

    # Save model
    torch.save(model.state_dict(), 'digital_twin_model.pt')
    scripted = torch.jit.script(model)
    scripted.save('digital_twin_scripted.pt')
    print("\nDigital twin saved successfully!")

    return model


if __name__ == '__main__':
    model = build_and_train_digital_twin()
