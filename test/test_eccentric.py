"""Public eccentric dispatch and nonspinning model contract, using small data."""

import h5py
import numpy as np
import pytest

from gwsurrogate import surrogate as public
from gwsurrogate.new import test_surrogate as analytic


@pytest.fixture
def model(tmp_path, monkeypatch):
    fixture = analytic.EccentricHigherModeTester()
    fixture.setUp()
    dimless = fixture.model
    filename = tmp_path / 'NRSurE_q4NoSpin.h5'
    with h5py.File(filename, 'w') as data:
        for name, holder in (
                ('inspiral', dimless.inspiral_surrogate),
                ('merger', dimless.merger_surrogate),
                ('dynamics', dimless.dynamics_surrogate),
                ('time_shift_GPR', dimless.time_shift_GPR)):
            holder._write_h5(data.create_group(name))
    def forbid_download(*args, **kwargs):
        pytest.fail('Local model loading must not download data.')
    monkeypatch.setattr(public.catalog, 'pull', forbid_download)
    return public.LoadSurrogate(str(filename))


def evaluate(model, **kwargs):
    options = dict(e=.2, meanano=.5)
    options.update(kwargs)
    return model(2., [0., 0., 0.], [0., 0., 0.], **options)


def test_full_domain_and_optional_dynamics(model):
    time, strain, dynamics = evaluate(model)
    expected_time, expected, _ = model._sur_dimless([2., .2, .5])
    np.testing.assert_array_equal(time, expected_time)
    assert dynamics is None
    for mode, values in expected.items():
        np.testing.assert_array_equal(strain[mode], values)
        ell, m = mode
        if m:
            np.testing.assert_array_equal(strain[(ell, -m)], (-1)**ell * values.conjugate())
    _, zero_freq, _ = evaluate(model, f_low=0, f_ref=0)
    for mode in strain:
        np.testing.assert_array_equal(zero_freq[mode], strain[mode])
    _, _, dynamics = evaluate(model, return_dynamics=True, times=time[::3])
    sparse = model._sur_dimless.dynamics_surrogate.domain
    np.testing.assert_array_equal(dynamics['radial_phase'], sparse)
    np.testing.assert_allclose(dynamics['time'], sparse - 1., rtol=0, atol=1e-14)
    dynamics['radial_phase'][:] = 0
    _, _, fresh = evaluate(model, return_dynamics=True)
    np.testing.assert_array_equal(fresh['radial_phase'], sparse)


@pytest.mark.parametrize('skip', [False, True])
@pytest.mark.parametrize('which,spin', [
    (0, [1e-16, 0, 0]), (0, [0, .1, 0]), (0, [0, 0, .1]),
    (1, [.1, 0, 0]), (1, [0, .1, 0]), (1, [0, 0, .1]),
    (0, [0, 0, np.nan]),
])
def test_nonzero_spins_always_rejected(model, skip, which, spin):
    spins = [[0, 0, 0], [0, 0, 0]]
    spins[which] = spin
    with pytest.raises(ValueError, match='^The model does not support spins!$'):
        model(2., *spins, e=.2, meanano=.5, skip_param_checks=skip)


@pytest.mark.parametrize('options', [
    {'e': None}, {'meanano': None}, {'e': np.nan}, {'meanano': np.inf},
    {'f_low': .01}, {'f_ref': .02}, {'df': .01},
    {'e': -.1}, {'e': .5}, {'meanano': -1.}, {'meanano': 7.},
])
def test_invalid_eccentric_requests(model, options):
    with pytest.raises(Exception):
        evaluate(model, **options)


def test_units_projection_and_requested_times(model):
    time, strain, _ = evaluate(model, mode_list=[(3, 3)])
    mass, distance = 60., 100.
    tscale = public._gwtools.Msuninsec * mass
    ascale = tscale * public._gwtools.c / (1e6 * distance * public._gwtools.PC_SI)
    requested = time[::3] * tscale
    original = requested.copy()
    returned, physical, dynamics = evaluate(model, M=mass, dist_mpc=distance,
        units='mks', times=requested, mode_list=[(3, 3)], return_dynamics=True)
    np.testing.assert_array_equal(requested, original)
    np.testing.assert_allclose(returned, requested, rtol=0, atol=1e-17)
    for mode in strain:
        np.testing.assert_allclose(physical[mode], ascale * strain[mode][::3], rtol=1e-12, atol=1e-30)
    assert len(dynamics['time']) == len(model._sur_dimless.dynamics_surrogate.domain)
    inclination, phi = .7, .3
    _, projected, _ = evaluate(model, mode_list=[(3, 3)], inclination=inclination, phi_ref=phi)
    expected = sum(public._sYlm(-2, *mode, inclination, np.pi/2 - phi) * values
                   for mode, values in strain.items())
    np.testing.assert_allclose(projected, expected, rtol=1e-14, atol=1e-14)


def test_basis_options_are_not_silently_ignored(model):
    with pytest.raises(ValueError, match='Basis tolerance options are unsupported'):
        public.NRSurE_q4NoSpin(model.h5filename, basis_tol_opts={})


def test_existing_model_dispatch_unchanged():
    class Existing(public.SurrogateEvaluator):
        def _load_dimless_surrogate(self, basis_tol_opts=None):
            def evaluate(x, **kwargs):
                assert kwargs['fM_low'] == .01 and kwargs['fM_ref'] == .02
                assert 'return_dynamics' not in kwargs
                return np.arange(4.), {(2, 2): np.ones(4, dtype=complex)}, None
            return evaluate

        def _get_intrinsic_parameters(self, q, chiA0, chiB0, precessing_opts,
                                      tidal_opts, par_dict):
            return [q, chiA0[2], chiB0[2]]

    model = Existing('existing', 'Time', {}, None, None)
    model(2., [0, 0, .1], [0, 0, .2], f_low=.01, f_ref=.02)
    with pytest.raises(ValueError, match='f_low must be specified'):
        model(2., [0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match='Eccentric parameters are unsupported'):
        model(2., [0, 0, 0], [0, 0, 0], f_low=.01, e=.2, meanano=.5)


@pytest.mark.parametrize('e,anomaly', [(0., 0.), (0., 2*np.pi), (.35, 0.), (.35, 2*np.pi)])
def test_parameter_boundaries_and_roundoff(model, e, anomaly):
    for q in (1., 4.):
        time, strain, _ = model(q, [0, 0, 0], [0, 0, 0], e=e, meanano=anomaly)
        assert np.all(np.diff(time) > 0)
        assert all(np.all(np.isfinite(values)) for values in strain.values())
    # Existing ParamSpace semantics admit only numerical roundoff beyond bounds.
    evaluate(model, e=-1e-14, meanano=2*np.pi + 1e-14)


@pytest.mark.parametrize('skip', [False, True])
@pytest.mark.parametrize('q,e,anomaly', [
    (.9, .2, .5), (5., .2, .5), (2., -1e-5, .5),
    (2., .35001, .5), (2., .2, -1e-5), (2., .2, 2*np.pi + 1e-5)])
def test_extrapolation_rejected_even_when_generic_checks_skipped(model, skip, q, e, anomaly):
    with pytest.raises(Exception):
        model(q, [0, 0, 0], [0, 0, 0], e=e, meanano=anomaly, skip_param_checks=skip)


@pytest.mark.parametrize('options', [
    {'times': []}, {'times': [[-2., -1.]]}, {'times': [-2., -2.]},
    {'times': [-2., np.nan]}, {'times': [-1e5, 0.]},
    {'dt': np.nan}, {'dt': np.inf}, {'dt': -.1}, {'dt': 0.},
    {'dt': .1, 'times': [-2., -1.]}, {'mode_list': [(2, -2)]},
    {'ellMax': 1}, {'ellMax': 2.5}, {'ellMax': 4},
])
def test_sampling_and_mode_errors(model, options):
    options = dict(options)
    if 'times' in options:
        options['times'] = np.asarray(options['times'])
    with pytest.raises(ValueError):
        evaluate(model, **options)


@pytest.mark.parametrize('mass', [20., 60., 100., 1e6])
def test_physical_domain_endpoints_roundtrip(model, mass):
    time, strain, _ = evaluate(model, mode_list=[(2, 2)])
    scale = mass * public._gwtools.Msuninsec
    requested = time[[0, -1]] * scale
    original = requested.copy()
    returned, sampled, _ = evaluate(model, mode_list=[(2, 2)],
        M=mass, dist_mpc=100., units='mks', times=requested)
    np.testing.assert_array_equal(requested, original)
    np.testing.assert_allclose(returned, requested, rtol=1e-15, atol=1e-17)
    amplitude = scale * public._gwtools.c / (1e8 * public._gwtools.PC_SI)
    np.testing.assert_allclose(sampled[(2, 2)], amplitude * strain[(2, 2)][[0, -1]],
                               rtol=1e-12, atol=1e-30)


@pytest.mark.parametrize('spin', [[], [0., 0.], [0., 0., 0., 0.], 0.])
def test_zero_spins_still_require_vectors(model, spin):
    with pytest.raises(ValueError, match='spin vectors of length 3'):
        model(2., spin, [0, 0, 0], e=.2, meanano=.5)


def test_bad_dynamics_and_merger_grids_fail_clearly(model, monkeypatch):
    dimless = model._sur_dimless
    original = dimless.dynamics_surrogate
    class BadDynamics:
        domain = original.domain
        def __call__(self, x):
            return np.zeros(len(self.domain))
    monkeypatch.setattr(dimless, 'dynamics_surrogate', BadDynamics())
    with pytest.raises(ValueError, match='finite and increasing'):
        evaluate(model)
    monkeypatch.setattr(dimless, 'dynamics_surrogate', original)
    dimless.merger_surrogate.domain[2] += .01
    with pytest.raises(ValueError, match='uniform cadence'):
        evaluate(model)


@pytest.mark.parametrize('overlap', [4, 5, 6, 7, 10, 11])
def test_short_even_and_odd_overlap_has_one_uniform_join(model, overlap):
    stitch = model._sur_dimless._stitch_inspiral_merger
    ti = .1 * np.arange(-40, -20 + overlap)
    tm = .1 * np.arange(-20, 21) + 4e-8
    time, strain = stitch(ti, tm, np.ones(len(ti)), np.full(len(tm), 3.))
    assert len(time) == 61
    np.testing.assert_allclose(np.diff(time), .1, rtol=0, atol=1e-7)
    assert strain[0] == 1. and strain[-1] == 3.
    assert np.all((strain >= 1.) & (strain <= 3.))
    assert np.all(np.diff(strain) >= 0.)


@pytest.mark.parametrize('skip', [False, True])
@pytest.mark.parametrize('anomaly', [-.1, 2*np.pi + .1])
def test_augmented_training_bounds_do_not_expand_public_anomaly_range(model, skip, anomaly):
    # Match the wider fit bounds in the supplied builder pickle. Public checks
    # must reject these requests before the fit/container checks can accept them.
    dimension = model._sur_dimless.inspiral_surrogate.param_space._params[2]
    dimension.min_val, dimension.max_val = -np.pi, 3*np.pi
    dimension.tol_min, dimension.tol_max = -np.pi + dimension.tol, 3*np.pi - dimension.tol
    with pytest.raises(ValueError, match=r'meanano must lie in \[0, 2\*pi\]'):
        model(2., [0, 0, 0], [0, 0, 0], e=.2, meanano=anomaly, skip_param_checks=skip)
