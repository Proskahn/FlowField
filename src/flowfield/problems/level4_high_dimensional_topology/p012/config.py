"""Liu et al. (2024): reported topology inputs and declared reconstruction choices."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math

DOI = '10.1016/j.applthermaleng.2024.123633'
MODEL_REVISION = 'liu-dimensional-cooling-topology-v1'
WEIGHTS = ((.2, .8), (.4, .6), (.6, .4), (.8, .2))
MESH_CELLS = {'coarse': 40, 'medium': 80, 'fine': 120}


@dataclass(frozen=True)
class TopologyConfig:
    # Fig. 2 dimensions. DC port centers are inferred from the illustration.
    geometry: str = 'SC'
    length: float = .1
    stub_length: float = .02
    # Empty front/back patches make depth bookkeeping only, not a 3D plate.
    depth: float = .004

    # Table 1 water/aluminum properties and Table 2 topology parameters.
    density: float = 983.1
    specific_heat: float = 4179.
    dynamic_viscosity: float = 4.699e-4
    fluid_conductivity: float = .659
    solid_conductivity: float = 237.
    reynolds: float = 100.
    darcy: float = 1e-4
    ramp_q: float = .05
    projection_beta: float = 16.
    projection_threshold: float = .5
    heat_coefficient: float = 1e6

    # Unreported topology temperatures/filter radius: explicit assumptions.
    inlet_temperature: float = 333.15
    source_temperature: float = 353.15
    filter_radius: float = .005

    mesh: str = 'coarse'
    # Default controls align all three meshes. Custom non-divisor dimensions
    # use cell-center sampling and can shift discrete support under refinement.
    design_nx: int = 20
    design_ny: int = 20
    scheme: int = 3
    volume_limit: float = .5
    volume_penalty: float = 100.

    iterations: int = 4000
    outer_tolerance: float = 1e-7
    balance_tolerance: float = 1e-5
    velocity_relaxation: float = .6
    pressure_relaxation: float = .3
    write_interval: int = 200
    diagnostic_interval: int = 10

    def __post_init__(self):
        if self.geometry not in ('SC', 'DC', 'ODC'):
            raise ValueError('geometry must be SC, DC, or ODC')
        if self.mesh not in MESH_CELLS:
            raise ValueError('mesh must be coarse, medium, or fine')
        integer_fields = ('design_nx', 'design_ny', 'scheme', 'iterations',
                          'write_interval', 'diagnostic_interval')
        for key in integer_fields:
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key, value in asdict(self).items():
            if key in (*integer_fields, 'geometry', 'mesh'):
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f'{key} must be positive and finite')
        if self.scheme not in range(1, len(WEIGHTS) + 1):
            raise ValueError('scheme must be one of the four paper weight pairs (1..4)')
        if not 2 <= min(self.design_nx, self.design_ny) <= max(self.design_nx, self.design_ny) <= self.mesh_cells:
            raise ValueError('Each design-grid dimension must be between 2 and the square mesh resolution')
        if not 0 < self.volume_limit < 1 or not 0 < self.projection_threshold < 1:
            raise ValueError('Volume limit and projection threshold must be in (0,1)')
        if self.source_temperature <= self.inlet_temperature:
            raise ValueError('source_temperature must exceed inlet_temperature')
        if self.fluid_conductivity >= self.solid_conductivity:
            raise ValueError('The aluminum conductivity must exceed the water conductivity')
        if any(v > 1 for v in (self.velocity_relaxation, self.pressure_relaxation)):
            raise ValueError('Relaxation factors must be in (0,1]')
        if self.outer_tolerance > 1e-7 or self.balance_tolerance > 1e-5:
            raise ValueError('Numerical qualification tolerances may only be tightened')
        # A Cartesian mesh must terminate every stub exactly at its outer end.
        stub_cells = self.stub_length / self.length * self.mesh_cells
        if stub_cells < 1 or not math.isclose(stub_cells, round(stub_cells), abs_tol=1e-9):
            raise ValueError('stub_length must be a positive integer number of mesh cells')

    @property
    def dimension(self):
        return self.design_nx * self.design_ny

    @property
    def mesh_cells(self):
        return MESH_CELLS[self.mesh]

    @property
    def weights(self):
        return WEIGHTS[self.scheme - 1]

    @property
    def port_width(self):
        return self.length * (.2 if self.geometry == 'SC' else .1)

    @property
    def inlet_speed(self):
        # The paper does not define the Re characteristic length. Port width is
        # a declared reconstruction choice, retained across all mesh levels.
        return self.reynolds * self.dynamic_viscosity / (self.density * self.port_width)

    @property
    def alpha_max(self):
        """Kinematic Brinkman sink in 1/s; Eq. 14's dimensional alpha divided by rho."""
        return self.dynamic_viscosity / (self.density * self.darcy * self.length**2)

    @property
    def heat_scale(self):
        """Fixed per-depth reference in W/m, inferred because normalization is unreported."""
        return self.heat_coefficient * (self.source_temperature - self.inlet_temperature) * self.length**2

    @property
    def dissipation_scale(self):
        """Fixed per-depth Brinkman reference in W/m; never refitted from CFD data."""
        return self.dynamic_viscosity * self.inlet_speed**2 / self.darcy

    def to_dict(self):
        return asdict(self)

    @property
    def fingerprint(self):
        payload = dict(config=self.to_dict(), revision=MODEL_REVISION)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
