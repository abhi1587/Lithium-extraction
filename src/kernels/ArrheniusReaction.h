//* ============================================================================
//* ArrheniusReaction Kernel Header
//* ============================================================================

#pragma once

#include "Kernel.h"

class ArrheniusReaction : public Kernel
{
public:
  static InputParameters validParams();

  ArrheniusReaction(const InputParameters & parameters);

protected:
  virtual Real computeQpResidual() override;
  virtual Real computeQpJacobian() override;
  virtual Real computeQpOffDiagJacobian(unsigned int jvar) override;

  /// Coupled temperature field
  const VariableValue & _temperature;

  /// Arrhenius parameters
  const Real _A;     // Pre-exponential factor [1/s]
  const Real _Ea;    // Activation energy [J/mol]
  const Real _n;     // Reaction order
  const Real _sign;  // +1 (production) or -1 (consumption)

  /// Optional coupled reactant
  const bool _has_coupled;
  const VariableValue & _coupled_reactant;
  const Real _coupled_order;

  /// Plasma enhancement factor
  const Real _plasma_factor;

  /// Universal gas constant
  const Real _R_gas;
};
