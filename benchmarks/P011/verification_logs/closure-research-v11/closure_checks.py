#!/usr/bin/env python3
"""Algebra-only source cross-checks; no CFD, fitting, or production imports.

Run from any directory: python3 closure_checks.py > closure-checks.json
The diffusion inversion is a lineage consistency test, not a recovered T0.
"""
import json
import math

R = 8.314462618
T_FEED = 343.14
P = 101325.0


def psat(T):
    c = T - 273.15
    return P * 10 ** (-2.1794 + .02953*c - 9.1837e-5*c*c + 1.4454e-7*c*c*c)


def saturated_vapor_concentration(T):
    return psat(T) / (R*T)


def vapor_check(concentration):
    low, high = 330.0, 370.0
    for _ in range(90):
        middle = (low + high) / 2
        if saturated_vapor_concentration(middle) < concentration:
            low = middle
        else:
            high = middle
    T_eq = (low + high) / 2
    assert math.isclose(saturated_vapor_concentration(T_eq), concentration, rel_tol=1e-12)
    return {
        "reported_water_concentration_mol_m3": concentration,
        "inferred_saturation_temperature_K": T_eq,
        "inferred_saturation_temperature_C": T_eq-273.15,
        "relative_humidity_if_at_feed_temperature": concentration*R*T_FEED/psat(T_FEED),
        "if_liquid_moles_per_bulk_channel_volume_saturation": concentration*.018/978.,
        "liquid_conversion_inputs": "Declared reconstruction rho_l=978 kg/m3, Mw=0.018 kg/mol; channel porosity=1. These are not newly recovered paper parameters.",
        "caveat": "The p9 text calls this liquid water; the Fig10 caption says water concentration. Vapor inversion is conditional, not a confirmed vapor target, measured temperature, or fit. Liquid conversion requires bulk-volume concentration convention."
    }


def diffusion_check(pair, D_cm2_s, T_ref, target_D):
    D_ref = D_cm2_s*1e-4
    inferred_T = T_ref*(target_D/D_ref)**(2/3)
    at_feed = D_ref*(T_FEED/T_ref)**1.5
    return {
        "pair": pair,
        "berning2003_tableI_D_m2_s": D_ref,
        "berning2003_tableI_T_ref_K": T_ref,
        "target_table2_D_m2_s": target_D,
        "berning_D_at_343_14K_and_same_pressure_m2_s": at_feed,
        "target_minus_berning_at_feed_percent": 100*(target_D/at_feed-1),
        "temperature_matching_target_with_berning_T_power_only_K": inferred_T,
    }


result = {
    "scope": "Independent algebraic checks from published observables/constitutive tables; no new CFD or parameter fitting.",
    "fixed_conditions": {"feed_temperature_K": T_FEED, "pressure_Pa": P, "gas_constant_J_mol_K": R},
    "water_observable": {
        "source": "Li2026 p9 text and p10 Fig10; saturation polynomial follows original Springer convention used in declared reconstruction",
        "source_phase_label": "p9 describes Fig10d as liquid water; Fig10 caption and colorbar do not specify phase or volume convention",
        "saturated_vapor_concentration_at_feed_mol_m3": saturated_vapor_concentration(T_FEED),
        "CFC": vapor_check(18.497), "IGA": vapor_check(18.512),
        "diagnostic": "Report vapor and liquid concentrations separately with their volume conventions. Only under a vapor interpretation: if local equilibrium is attained and Tmax is below about 356.9K, that concentration cannot be produced by membrane conductivity alone."
    },
    "diffusivity_lineage": {
        "source": "Target Table2 and Berning&Djilali JES2003 TableI (PDFp4); exponent1.5 from both sources",
        "pressure_scope": "At identical pressure only. JES2003 Eq29 prints p/p0, whereas target Eq9 prints P0/P. This cross-check does not import the former pressure dependence.",
        "pairs": [diffusion_check(*row) for row in [
            ("H2/H2O", .915, 307.1, 1.111e-4),
            ("N2/H2O", .256, 307.5, 3.107e-5),
            ("O2/H2O", .282, 308.1, 3.405e-5),
            ("O2/N2", .220, 293.2, 2.897e-5),
        ]],
        "inference": "These implied temperatures are not identical; this lineage check does not uniquely recover target T0. Retain the declared target reference convention in the isolated frame correction."
    },
    "sorption_dimension_check": {
        "source": "Ge etal2005 author-institution abstract, 353K, DOI10.1149/1.1899263",
        "absorption_coefficient_divided_by_water_volume_fraction_m_s": 3.53e-5,
        "desorption_coefficient_divided_by_water_volume_fraction_m_s": 1.42e-4,
        "desorption_over_absorption": 1.42e-4/3.53e-5,
        "conditional_conversion": "If S=epsilon_i*C_site*k_s*(lambda_eq-lambda) and interfacial N=k_a*C_site*(lambda_eq-lambda), then S=a_i*N implies k_s=a_i*k_a/epsilon_i.",
        "units": "a_i[m^-1] times k_a[m s^-1] / epsilon_i[1] gives k_s[s^-1].",
        "unidentified_inputs": ["CL gas-ionomer interfacial area density a_i", "CL ionomer volume fraction", "same driving-force convention", "temperature dependence between353K and343.14K"],
        "conclusion": "A surface coefficient cannot directly replace the reconstruction's volumetric rate10/s; no numerical replacement is inferred."
    }
}
print(json.dumps(result, indent=2, allow_nan=False))
