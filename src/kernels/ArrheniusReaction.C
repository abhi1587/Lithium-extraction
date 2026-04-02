//* ============================================================================
//* ArrheniusReaction Kernel for MOOSE
//* ============================================================================
//* Implements temperature-dependent Arrhenius reaction kinetics:
//*   R = A * C^n * exp(-Ea / (R_gas * T))
//*
//* Used for:
//*   - LiCoO2 decomposition: LiCoO2 → 0.5 Li2O + CoO + 0.25 O2
//*   - Li2O carbothermic reduction: Li2O + CO → 2Li(g) + CO2
//*   - CO2 thermal dissociation: CO2 → CO + O
//*
//* This is a custom kernel. Register in the app's registerObjects().
//* ============================================================================

#include "ArrheniusReaction.h"

registerMooseObject("LiPlasmaApp", ArrheniusReaction);

InputParameters
ArrheniusReaction::validParams()
{
  InputParameters params = Kernel::validParams();
  params.addClassDescription(
      "Arrhenius reaction kernel: R = sign * A * C^n * exp(-Ea/(R*T)) "
      "with optional coupled reactant dependency.");

  params.addRequiredCoupledVar("temperature", "Temperature variable [K]");
  params.addRequiredParam<Real>("pre_exponential", "Pre-exponential factor A [1/s]");
  params.addRequiredParam<Real>("activation_energy", "Activation energy Ea [J/mol]");
  params.addParam<Real>("reaction_order", 1.0, "Reaction order n w.r.t. this species");
  params.addParam<Real>("sign", -1.0, "Sign: -1 for consumption, +1 for production");

  // Optional: coupling to another reactant (e.g., CO for Li2O + CO reaction)
  params.addCoupledVar("coupled_reactant", "Optional coupled reactant concentration");
  params.addParam<Real>("coupled_order", 1.0, "Reaction order w.r.t. coupled reactant");

  // Plasma enhancement factor (vibrational excitation lowers effective Ea)
  // Per Argo/INL guidance: this is a KEY uncertain parameter.
  // Non-equilibrium plasma can excite CO2 vibrational modes, effectively
  // lowering the activation barrier for reactions by 30-70%.
  // Range: 1.0 (no enhancement, purely thermal) to 0.3 (70% Ea reduction).
  // MUST be calibrated from experiments — see bayesian_calibration.py
  params.addParam<Real>("plasma_enhancement", 1.0,
      "Factor to reduce Ea in plasma environment (1.0 = no enhancement, "
      "0.5 = Ea halved due to vibrational excitation)");

  return params;
}

ArrheniusReaction::ArrheniusReaction(const InputParameters & parameters)
  : Kernel(parameters),
    _temperature(coupledValue("temperature")),
    _A(getParam<Real>("pre_exponential")),
    _Ea(getParam<Real>("activation_energy")),
    _n(getParam<Real>("reaction_order")),
    _sign(getParam<Real>("sign")),
    _has_coupled(isCoupled("coupled_reactant")),
    _coupled_reactant(_has_coupled ? coupledValue("coupled_reactant") : _zero),
    _coupled_order(getParam<Real>("coupled_order")),
    _plasma_factor(getParam<Real>("plasma_enhancement")),
    _R_gas(8.314462)  // Universal gas constant [J/(mol·K)]
{
}

Real
ArrheniusReaction::computeQpResidual()
{
  // Temperature safety (avoid division by zero or negative T)
  const Real T = std::max(_temperature[_qp], 100.0);

  // Arrhenius rate: k = A * exp(-Ea_eff / (R * T))
  const Real Ea_eff = _Ea * _plasma_factor;
  const Real k = _A * std::exp(-Ea_eff / (_R_gas * T));

  // Concentration dependence: C^n
  const Real C = std::max(_u[_qp], 0.0);  // Prevent negative concentrations
  const Real C_dep = std::pow(C, _n);

  // Coupled reactant dependence (if present)
  Real coupled_dep = 1.0;
  if (_has_coupled)
  {
    const Real C_coupled = std::max(_coupled_reactant[_qp], 0.0);
    coupled_dep = std::pow(C_coupled, _coupled_order);
  }

  // Reaction rate: R = sign * k * C^n * C_coupled^m
  const Real rate = _sign * k * C_dep * coupled_dep;

  // Weak form: ∫ R * ψ dΩ
  return -rate * _test[_i][_qp];
}

Real
ArrheniusReaction::computeQpJacobian()
{
  const Real T = std::max(_temperature[_qp], 100.0);
  const Real Ea_eff = _Ea * _plasma_factor;
  const Real k = _A * std::exp(-Ea_eff / (_R_gas * T));

  const Real C = std::max(_u[_qp], 1e-20);

  // d(rate)/d(C) = sign * k * n * C^(n-1) * coupled_dep
  Real coupled_dep = 1.0;
  if (_has_coupled)
    coupled_dep = std::pow(std::max(_coupled_reactant[_qp], 0.0), _coupled_order);

  const Real drate_dC = _sign * k * _n * std::pow(C, _n - 1.0) * coupled_dep;

  return -drate_dC * _phi[_j][_qp] * _test[_i][_qp];
}

Real
ArrheniusReaction::computeQpOffDiagJacobian(unsigned int jvar)
{
  // Off-diagonal w.r.t. temperature
  if (jvar == coupled("temperature"))
  {
    const Real T = std::max(_temperature[_qp], 100.0);
    const Real Ea_eff = _Ea * _plasma_factor;
    const Real k = _A * std::exp(-Ea_eff / (_R_gas * T));

    const Real C = std::max(_u[_qp], 0.0);
    Real coupled_dep = 1.0;
    if (_has_coupled)
      coupled_dep = std::pow(std::max(_coupled_reactant[_qp], 0.0), _coupled_order);

    // dk/dT = k * Ea / (R * T^2)
    const Real dk_dT = k * Ea_eff / (_R_gas * T * T);
    const Real drate_dT = _sign * dk_dT * std::pow(C, _n) * coupled_dep;

    return -drate_dT * _phi[_j][_qp] * _test[_i][_qp];
  }

  // Off-diagonal w.r.t. coupled reactant
  if (_has_coupled && jvar == coupled("coupled_reactant"))
  {
    const Real T = std::max(_temperature[_qp], 100.0);
    const Real Ea_eff = _Ea * _plasma_factor;
    const Real k = _A * std::exp(-Ea_eff / (_R_gas * T));

    const Real C = std::max(_u[_qp], 0.0);
    const Real C_coupled = std::max(_coupled_reactant[_qp], 1e-20);

    const Real drate_dCc = _sign * k * std::pow(C, _n) *
                           _coupled_order * std::pow(C_coupled, _coupled_order - 1.0);

    return -drate_dCc * _phi[_j][_qp] * _test[_i][_qp];
  }

  return 0.0;
}
