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
    with pytest.raises((ValueError, Exception)):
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
