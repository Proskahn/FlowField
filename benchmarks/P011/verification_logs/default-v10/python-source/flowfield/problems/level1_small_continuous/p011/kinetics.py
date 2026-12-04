"""Explicit Butler--Volmer conventions and a no-loss kinetic diagnostic.

Transfer coefficients here are the effective exponent factors multiplying
F*eta/(R*T). If a source defines alpha*n instead, that product must be supplied;
this implementation does not infer a rate-limiting electron count from overall
reaction stoichiometry. Positive current denotes oxidation.
"""
import math
from numbers import Real

FARADAY = 96485.33212
RGAS = 8.314462618
CFC_ACTIVE_AREA_M2 = 40e-6
CATALYST_THICKNESS_M = .0129e-3


def _positive(value, name, *, zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value < 0 if zero else value <= 0)):
        qualifier = 'nonnegative' if zero else 'positive'
        raise ValueError(f'{name} must be {qualifier} and finite')
    return float(value)


def transfer_coefficients(config, electrode):
    """Return oxidation/reduction factors, accepting older config objects.

    Legacy transfer_coefficient supplies only omitted/None branch values.
    A canonical configuration records every resolved branch explicitly.
    """
    if electrode not in ('anode', 'cathode'):
        raise ValueError('Electrode must be anode or cathode')
    values = []
    for branch in ('oxidation', 'reduction'):
        name = f'{electrode}_{branch}_transfer_coefficient'
        value = getattr(config, name, None)
        if value is None:
            value = config.transfer_coefficient
        values.append(_positive(value, name))
    return tuple(values)


def concentration_parameters(config, electrode):
    """Return the electrode's molar reference (mol/m^3) and reaction order.

    Missing/None overrides use the shared legacy fields, including when
    auditing historical configuration objects that predate these overrides.
    """
    if electrode not in ('anode', 'cathode'):
        raise ValueError('Electrode must be anode or cathode')
    values = []
    for parameter in ('reference_concentration', 'concentration_exponent'):
        name = f'{electrode}_{parameter}'
        value = getattr(config, name, None)
        if value is None:
            value = getattr(config, parameter)
        values.append(_positive(value, name))
    return tuple(values)


def kinetic_provenance(config):
    """Record the convention and unresolved source parameters with each case."""
    return dict(
        law='j_ref(T)*(c/c_ref)^gamma*(1-s)^1.5*'
            '[exp(alpha_oxidation*F*eta/(R*T))-exp(-alpha_reduction*F*eta/(R*T))]',
        positive_current='oxidation',
        coefficient_convention='Effective exponent factors; no additional electron-number multiplier',
        coefficients={electrode: dict(zip(('oxidation', 'reduction'),
                                          transfer_coefficients(config, electrode)))
                      for electrode in ('anode', 'cathode')},
        concentration_parameters={electrode: dict(zip(('reference_mol_m3', 'exponent'),
                                                       concentration_parameters(config, electrode)))
                                  for electrode in ('anode', 'cathode')},
        exchange_current_units='A/m^3; already volumetric, no extra catalyst-area multiplier',
        kinetic_reference_temperature_K=config.kinetic_reference_temperature,
        activation_energies_J_mol=dict(anode=config.activation_energy_anode,
                                      cathode=config.activation_energy_cathode),
        temperature_law='j_ref(T)=j_ref*exp[Ea/R*(1/T_ref-1/T)]; Ea=0 means constant reference current',
        membrane_conductivity=dict(
            model=getattr(config,'membrane_conductivity_model','local_hydration'),
            law='sigma=(0.5139*lambda_sigma-0.326)*exp[1268*(1/303-1/T)] S/m',
            saturated_vapor_interpretation='Constitutive approximation: lambda_sigma=14.003 only in the PEM, '
                'at local T; transported lambda and conservative water sources are unchanged. '
                'CL conductivity retains local lambda in saturated_vapor mode.',
            saturated_vapor_all_ionomer_interpretation='Constitutive approximation: lambda_sigma=14.003 '
                'in PEM and both CL ionomer phases, at local T. The CL ionomer_fraction^1.5 correction '
                'is retained. Transported water is unchanged unless a separate water model prescribes it.',
            paper_validated=False),
        source_status='Li2026 omits numerical transfer coefficients, orders and kinetic temperature law. '
                      'Its cited Xia2021 p5 verifies coefficients1 and H2/O2 orders0.5/1 for a different '
                      'parameter set, but supplies no kinetic reference temperature or activation energies. '
                      'Configured values remain explicit reconstruction inputs, not verified Li2026 author settings.',
        default_policy='The source-informed default borrows Xia2021 coefficients1, H2/O2 orders0.5/1 and CL porosity0.3 while '
                       'retaining the target paper exchange currents and reference concentrations. '
                       'Zero activation energies implement the printed constant-reference-current law; '
                       'they are not fitted kinetic data. OCV1.18V remains an explicit reconstruction choice. '
                       'The v9 default evaluates PEM conductivity at unit vapor activity to represent the '
                       'paper full-wetting material assumption; transported water and CL conductivity remain '
                       'local. This does not impose a saturated transported water state. All-ionomer and '
                       'prescribed-wet-vapor modes are separate exploratory assumptions.',
        paper_validated=False)


def _arguments(prefactor, overpotential_V, temperature_K,
               oxidation_coefficient, reduction_coefficient):
    prefactor = _positive(prefactor, 'prefactor', zero=True)
    temperature_K = _positive(temperature_K, 'temperature_K')
    oxidation_coefficient = _positive(oxidation_coefficient, 'oxidation_coefficient')
    reduction_coefficient = _positive(reduction_coefficient, 'reduction_coefficient')
    if (isinstance(overpotential_V, bool) or not isinstance(overpotential_V, Real)
            or not math.isfinite(overpotential_V)):
        raise ValueError('overpotential_V must be finite')
    beta = FARADAY / (RGAS * temperature_K)
    return prefactor, oxidation_coefficient * beta, reduction_coefficient * beta


def butler_volmer_rate(prefactor, overpotential_V, temperature_K,
                      oxidation_coefficient, reduction_coefficient):
    """Return signed reaction current in the same units as prefactor.

    expm1 avoids subtracting two rounded-to-one exponentials close to
    equilibrium. Exponentials are not clipped to conceal extreme inputs.
    """
    prefactor, oxidation, reduction = _arguments(
        prefactor, overpotential_V, temperature_K,
        oxidation_coefficient, reduction_coefficient)
    if prefactor == 0:
        return 0.
    return prefactor * (math.expm1(oxidation * overpotential_V)
                        - math.expm1(-reduction * overpotential_V))


def butler_volmer_slope(prefactor, overpotential_V, temperature_K,
                       oxidation_coefficient, reduction_coefficient):
    """Analytic derivative of butler_volmer_rate with respect to eta in volts."""
    prefactor, oxidation, reduction = _arguments(
        prefactor, overpotential_V, temperature_K,
        oxidation_coefficient, reduction_coefficient)
    if prefactor == 0:
        return 0.
    return prefactor * (oxidation * math.exp(oxidation * overpotential_V)
                        + reduction * math.exp(-reduction * overpotential_V))


def ideal_cathode_kinetic_diagnostic(config):
    """Evaluate CFC cathode kinetics at uniform humidified inlet conditions.

    This diagnostic assigns the full open-circuit minus terminal voltage to
    cathode activation: no anode activation, electronic/protonic voltage loss,
    oxygen depletion, or liquid blockage; temperature stays at the inlet value.
    It is not CFD or a rigorous global upper bound: a coupled state may change
    temperature, composition, and equilibrium potential. No paper datum enters
    the calculation. All current integrations use the 12.9 um catalyst layer
    and inferred 20 mm by 2 mm active area in SI units.
    """
    temperature = config.temperature_K
    celsius = temperature - 273.15
    saturation_pressure = 101325 * 10**(
        -2.1794 + .02953*celsius - 9.1837e-5*celsius**2 + 1.4454e-7*celsius**3)
    water_pressure = config.humidity_percent * .01 * saturation_pressure
    oxygen_concentration = .21 * (config.outlet_pressure - water_pressure) / (RGAS * temperature)
    if oxygen_concentration <= 0:
        raise ValueError('Humidified inlet must retain positive oxygen concentration')
    reference_concentration, concentration_exponent = concentration_parameters(config, 'cathode')
    prefactor = (config.exchange_current_cathode
                 * math.exp(config.activation_energy_cathode / RGAS
                            * (1/config.kinetic_reference_temperature - 1/temperature))
                 * (oxygen_concentration/reference_concentration)**concentration_exponent)
    oxidation, reduction = transfer_coefficients(config, 'cathode')
    overpotential = config.cell_voltage - config.open_circuit_voltage
    try:
        reaction = butler_volmer_rate(prefactor, overpotential, temperature, oxidation, reduction)
    except OverflowError as exc:
        raise ValueError('Ideal cathode rate exceeds floating-point range; '
                         'review the kinetic inputs. The diagnostic does not clip exponentials.') from exc
    current_density = -reaction * CATALYST_THICKNESS_M
    current = current_density * CFC_ACTIVE_AREA_M2
    output = config.cell_voltage * current
    return dict(
        kind='isothermal_uniform_inlet_cathode_kinetics',
        cfd_executed=False, rigorous_upper_bound=False, paper_validated=False,
        assumptions=['uniform humidified inlet oxygen concentration', 'no liquid blockage',
                     'inlet temperature throughout', 'zero electronic and protonic voltage loss',
                     'zero anode activation loss', 'full voltage loss assigned to cathode activation'],
        temperature_K=temperature, cathode_oxygen_concentration_mol_m3=oxygen_concentration,
        cathode_reference_concentration_mol_m3=reference_concentration,
        cathode_concentration_exponent=concentration_exponent,
        cathode_prefactor_A_m3=prefactor, cathode_overpotential_V=overpotential,
        cathode_oxidation_transfer_coefficient=oxidation,
        cathode_reduction_transfer_coefficient=reduction,
        catalyst_thickness_m=CATALYST_THICKNESS_M, active_area_m2=CFC_ACTIVE_AREA_M2,
        reaction_current_A_m3=reaction, current_A=current,
        current_density_A_m2=current_density, current_density_A_cm2=current_density/1e4,
        output_power_W=output, power_density_mW_cm2=output/CFC_ACTIVE_AREA_M2*.1)
