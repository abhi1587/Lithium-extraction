//* ============================================================================
//* PlasmaTransportMaterial — NN-accelerated plasma property evaluation
//* ============================================================================
//* Evaluates CO2 plasma transport properties using either:
//*   1. Tabulated data (PiecewiseLinear interpolation)
//*   2. Neural network surrogate (LibTorch integration)
//*
//* Properties computed:
//*   - Electrical conductivity σ(T,P)
//*   - Thermal conductivity κ(T,P)
//*   - Dynamic viscosity μ(T,P)
//*   - Density ρ(T,P)
//*   - Specific heat Cp(T,P)
//*   - Net emission coefficient ε_net(T,P)
//*
//* The NN surrogate provides ~1000x speedup over on-the-fly LTE
//* composition calculations with Chapman-Enskog transport.
//* ============================================================================

#pragma once

#include "Material.h"

#ifdef LIBTORCH_ENABLED
#include <torch/script.h>
#endif

class PlasmaTransportMaterial : public Material
{
public:
  static InputParameters validParams();

  PlasmaTransportMaterial(const InputParameters & parameters);

protected:
  virtual void computeQpProperties() override;

  /// Coupled temperature variable
  const VariableValue & _temperature;

  /// Operating pressure [Pa]
  const Real _pressure;

  /// Whether to use neural network surrogate
  const bool _use_nn;

  /// Material properties (output)
  MaterialProperty<Real> & _sigma;    // Electrical conductivity
  MaterialProperty<Real> & _kappa;    // Thermal conductivity
  MaterialProperty<Real> & _mu;       // Dynamic viscosity
  MaterialProperty<Real> & _rho;      // Density
  MaterialProperty<Real> & _cp;       // Specific heat
  MaterialProperty<Real> & _eps_net;  // Net emission coefficient

#ifdef LIBTORCH_ENABLED
  /// TorchScript model for NN evaluation
  torch::jit::script::Module _nn_model;
#endif

  /// Tabulated data (fallback)
  void computeFromTables(Real T, Real P);
  void computeFromNN(Real T, Real P);
};
