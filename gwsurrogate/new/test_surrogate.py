#!/usr/bin/env python

import numpy as np
import os
import unittest
from unittest.mock import patch

if __package__ in ("", None): # py2 and py3 compatible
  # setting __package__ to gwsurrogate.new so relative imports work
  __package__="gwsurrogate.new"

from gwsurrogate.new import surrogate, nodeFunction

TEST_FILE = 'test.h5' # Gets created and deleted


def _tear_down():
    if os.path.isfile(TEST_FILE):
        os.remove(TEST_FILE)

def _set_up():
    # Don't overwrite this in case it's actually needed by something else
    if os.path.isfile(TEST_FILE):
        raise Exception("{} already exists! Please move or remove it.")


class BaseTest(unittest.TestCase):

    def setUp(self):
        _set_up()

    def tearDown(self):
        _tear_down()


class SplinterpTester(BaseTest):

    def setUp(self):
        super(SplinterpTester, self).setUp()
        xmin = 0.
        xmax = 10.
        n_sparse = 60
        n_dense = 237
        self.abs_tol = 1.e-4
        self.x_sparse = np.linspace(xmin, xmax, n_sparse)
        self.x_dense = np.linspace(xmin, xmax, n_dense)

    def test_real(self):
        y_sparse = np.sin(self.x_sparse)
        y_dense = np.sin(self.x_dense)
        y_interp = surrogate._splinterp(self.x_dense, self.x_sparse, y_sparse)
        self.assertLess(np.max(abs(y_interp - y_dense)), self.abs_tol)

    def test_complex(self):
        y_sparse = np.exp(1.j*self.x_sparse)
        y_dense = np.exp(1.j*self.x_dense)
        y_interp = surrogate._splinterp(self.x_dense, self.x_sparse, y_sparse)
        self.assertLess(np.max(abs(y_interp - y_dense)), self.abs_tol)

class ParamSpaceTester(BaseTest):

    def _test_ParamDim_nudge(self, tol, xmin, xmax):
        pd = surrogate.ParamDim("mass", xmin, xmax, rtol=tol/(xmax - xmin))
        self.assertEqual(pd.nudge(xmin - 0.9*tol), xmin + tol)
        self.assertEqual(pd.nudge(xmax + 0.9*tol), xmax - tol)
        with self.assertRaises(Exception):
            pd.nudge(xmin - 1.1*tol)
        with self.assertRaises(Exception):
            pd.nudge(xmax + 1.1*tol)
        for x in [xmin + tol, 0.5*(xmin + xmax), xmax - tol]:
            self.assertEqual(pd.nudge(x), x)

    def test_ParamDim(self):
        # Test nudge
        self._test_ParamDim_nudge(1.e-4, 0., 1.)
        self._test_ParamDim_nudge(1.e-4, 5., 123)

        # Test save/load
        pd = surrogate.ParamDim("Length in beardseconds", 0.1, 1.e5)
        pd.save(TEST_FILE)
        pd2 = surrogate.ParamDim("", 0, 1)
        pd2.load(TEST_FILE)
        self.assertEqual(pd2.name, "Length in beardseconds")
        self.assertEqual(pd2.min_val, 0.1)
        self.assertEqual(pd2.max_val, 1.e5)

    def _test_ParamSpace_nudge(self, xmins, xmaxs, tols):
        params = []
        for xmin, xmax, tol in zip(xmins, xmaxs, tols):
            pd =  surrogate.ParamDim("x", xmin, xmax, rtol=tol/(xmax - xmin))
            params.append(pd)
        ps = surrogate.ParamSpace("param space", params)

        # Nudge all
        xmin = np.array([x for x in xmins])
        xmax = np.array([x for x in xmaxs])
        for i in range(len(xmins)):
            xmin[i] -= 0.9 * tols[i]
            xmax[i] += 0.9 * tols[i]
        xmin = ps.nudge_params(xmin)
        xmax = ps.nudge_params(xmax)
        for i in range(len(xmins)):
            self.assertEqual(xmin[i], xmins[i] + tols[i])
            self.assertEqual(xmax[i], xmaxs[i] - tols[i])

        # Nudge one
        xmin = np.array([x for x in xmins])
        xmax = np.array([x for x in xmaxs])
        for i in range(len(xmins)):
            xmin[i] -= 0.9 * tols[i]
            xmax[i] += 0.9 * tols[i]
            xmin = ps.nudge_params(xmin)
            xmax = ps.nudge_params(xmax)
            self.assertEqual(xmin[i], xmins[i] + tols[i])
            self.assertEqual(xmax[i], xmaxs[i] - tols[i])

        # Check Exceptions
        for i in range(len(xmins)):
            xmin = np.array([x for x in xmins])
            xmax = np.array([x for x in xmaxs])
            xmin[i] -= 1.1*tols[i]
            xmax[i] += 1.1*tols[i]
            with self.assertRaises(Exception):
                ps.nudge_params(xmin)
            with self.assertRaises(Exception):
                ps.nudge_params(xmax)

        # Check unmodified
        x = np.array([x + tol for x, tol in zip(xmins, tols)])
        check_params = [1*x]
        for i in range(len(xmins)):
            x[i] += 0.5*(xmaxs[i] - xmins[i]) - tols[i]
            check_params.append(1*x)
        for i in range(len(xmins)):
            x[i] += 0.5*(xmaxs[i] - xmins[i]) - tols[i]
            check_params.append(1*x)
        for x in check_params:
            x2 = ps.nudge_params(x)
            for xi, xi2 in zip(x, x2):
                self.assertEqual(xi, xi2)
        return ps

    def test_ParamSpace(self):
        ps = self._test_ParamSpace_nudge([0.], [1.], [1.e-4])
        ps = self._test_ParamSpace_nudge([1., 2., 100.],
                                         [1.1, 100., 101.],
                                         [1.e-4, 1.e-5, 1.e-6])

        # Test saving/loading
        ps.save(TEST_FILE)
        ps2 = surrogate.ParamSpace("", [])
        ps2.load(TEST_FILE)
        self.assertEqual(ps.name, ps2.name)
        self.assertEqual(ps.dim, ps2.dim)
        for i in range(ps.dim):
            pd = ps._params[i]
            pd2 = ps2._params[i]
            self.assertEqual(pd.min_val, pd2.min_val)
            self.assertEqual(pd.max_val, pd2.max_val)
            self.assertEqual(pd.tol, pd2.tol)

class SingleFunctionSurrogateTester(BaseTest):

    def test_SingleFunctionSurrogate_NoChecks(self):
        ei = np.array([np.ones(10), np.linspace(3., 6., 10)])
        node_functions = []
        for i in range(2):
            dummy = nodeFunction.DummyNodeFunction()
            node_functions.append(nodeFunction.NodeFunction('node_%s'%(i),
                    node_function=dummy))
        sfs_nc = surrogate._SingleFunctionSurrogate_NoChecks('test', ei,
                                                             node_functions)
        res = sfs_nc([1.0])
        for r, t in zip(res, np.linspace(3., 6., 10)):
            self.assertEqual(r, 1. + t)

        res = sfs_nc(1.0)
        for r, t in zip(res, np.linspace(3., 6., 10)):
            self.assertEqual(r, 1. + t)

        sfs_nc.save(TEST_FILE)
        sfs_nc2 = surrogate._SingleFunctionSurrogate_NoChecks('', np.array([]),
                                                              [])
        sfs_nc2.load(TEST_FILE)
        self.assertEqual(np.max(abs(sfs_nc2.ei_basis - sfs_nc.ei_basis)), 0.)

    def test_SingleFunctionSurrogate(self):
        pd = surrogate.ParamDim('mass', 1., 2.)
        ps = surrogate.ParamSpace('params', [pd])
        t = np.linspace(0., 10., 10)
        ei = np.array([np.ones(10), 1*t])
        nf = []
        for i in range(2):
            dummy = nodeFunction.DummyNodeFunction()
            nf.append(nodeFunction.NodeFunction('node_%s'%(i),
                    node_function=dummy))
        sfs = surrogate.SingleFunctionSurrogate('s', t, ps, ei, nf)

        def check(x, x_nudged, sur):
            res = sur(x)
            ans = x_nudged*(1 + t)
            for r, a in zip(res, ans):
                self.assertEqual(r, a)

        def check_cases(sur):
            check(1.0, 1.0 + 1.e-12, sur)
            check(np.array([1.0]), 1.0 + 1.e-12, sur)
            check(1.0 - 1.e-13, 1.0 + 1.e-12, sur)

        check_cases(sfs)

        sfs.save(TEST_FILE)
        sfs2 = surrogate.SingleFunctionSurrogate()
        sfs2.load(TEST_FILE)

        check_cases(sfs2)


class Eccentric22Tester(unittest.TestCase):

    def test_overlap_matches_samples_despite_roundoff(self):
        model = surrogate.EccentricDecomposedSurrogateSingleMode()
        ti = .1 * np.arange(-40, 1)
        tm = .1 * np.arange(-20, 21) + 4e-8
        hi = np.full(len(ti), 2 + 3.j)
        hm = np.full(len(tm), 2 + 3.j)
        time, strain = model._stitch_inspiral_merger(ti, tm, hi, hm)
        self.assertEqual(len(time), 61)
        np.testing.assert_allclose(np.diff(time), .1, rtol=0, atol=1e-7)
        np.testing.assert_allclose(strain, 2 + 3.j, rtol=0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, 'grids do not match'):
            model._stitch_inspiral_merger(ti, tm + .04, hi, hm)
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            model._stitch_inspiral_merger(ti, .1 * np.arange(-1, 21), hi,
                                         np.ones(22, dtype=complex))

    def test_separate_time_shift_and_coorbital_interpolation(self):
        domain = np.linspace(-10.05, -.05, 101)
        merger_domain = np.arange(-2., 2.1, .1)
        params = surrogate.ParamSpace('analytic', [
            surrogate.ParamDim('q', 1., 4.), surrogate.ParamDim('e', 0., .35),
            surrogate.ParamDim('meanano', 0., 2 * np.pi)])

        def constant(value):
            return nodeFunction.NodeFunction('constant', nodeFunction.DummyNodeFunction(value))

        def piece(values):
            return np.asarray(values)[None, :], [constant(1.)]

        model = surrogate.EccentricDecomposedSurrogateSingleMode(
            domain_inspiral=domain, domain_merger=merger_domain, param_space=params,
            coorb_mode_data_inspiral={(2, 2): {
                'amp': piece(np.ones(len(domain))), 'phase': piece(domain ** 2)}},
            coorb_mode_data_merger={(2, 2): {
                'amp': piece(np.ones(len(merger_domain))), 'phase': piece(merger_domain ** 2)}},
            dynamics_surrogate=surrogate.SingleFunctionSurrogate(
                'time', domain, params, *piece(domain)), time_shift_GPR=constant(-1.))
        ti, tm, hi, hm = model._evaluate_22([2., .2, .5])
        np.testing.assert_allclose(ti[[0, -1]], [-11., -1.1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(hi, np.exp(-1.j * ((ti + 1) ** 2 - 1)), rtol=0, atol=2e-12)
        np.testing.assert_allclose(hm, np.exp(-1.j * tm ** 2), rtol=0, atol=2e-12)
        for options in ({'dtM': 0}, {'dtM': -.1}, {'dtM': .1, 'timesM': [-2, -1]},
                        {'timesM': [-2, -3]}, {'fM_low': .01}):
            with self.assertRaises(ValueError):
                model([2., .2, .5], **options)


class EccentricHigherModeTester(unittest.TestCase):

    def setUp(self):
        domain = np.linspace(-10.05, -.05, 101)
        merger = np.arange(-2., 2.1, .1)
        params = surrogate.ParamSpace('analytic', [
            surrogate.ParamDim('q', 1., 4.), surrogate.ParamDim('e', 0., .35),
            surrogate.ParamDim('meanano', 0., 2 * np.pi)])

        def piece(values):
            node = nodeFunction.NodeFunction('constant', nodeFunction.DummyNodeFunction(1.))
            return np.asarray(values)[None, :], [node]

        def modes(t, merger=False):
            return {
                (2, 2): {'amp': piece(np.ones(len(t))), 'phase': piece(t ** 2)},
                (3, 3): {'re': piece((4 + .03 * t) if merger else (2 + .01 * t)),
                         'im': piece((5 + .04 * t) if merger else (3 + .02 * t))},
                (2, 0): {'re': piece(.5 + .05 * t)},
                (3, 0): {'im': piece(-.75 + .06 * t)},
            }

        self.model = surrogate.EccentricDecomposedSurrogateSingleMode(
            domain_inspiral=domain, domain_merger=merger, param_space=params,
            coorb_mode_data_inspiral=modes(domain), coorb_mode_data_merger=modes(merger, True),
            dynamics_surrogate=surrogate.SingleFunctionSurrogate('time', domain, params, *piece(domain)),
            time_shift_GPR=nodeFunction.NodeFunction('shift', nodeFunction.DummyNodeFunction(-1.)))
        self.x = [2., .2, .5]

    def test_common_phase_and_pure_m0_components(self):
        ti, tm, hi, hm = self.model._evaluate_modes(self.x, self.model.inspiral_surrogate.sur_keys)
        sparse_time = ti + 1
        phase = sparse_time ** 2 - 1
        expected = (2 + .01 * sparse_time + 1.j * (3 + .02 * sparse_time)) * np.exp(-1.5j * phase)
        np.testing.assert_allclose(hi[(3, 3)], expected, rtol=0, atol=1e-11)
        expected_merger = (4 + .03 * tm + 1.j * (5 + .04 * tm)) * np.exp(-1.5j * tm ** 2)
        np.testing.assert_allclose(hm[(3, 3)], expected_merger, rtol=0, atol=1e-12)
        np.testing.assert_allclose(hi[(2, 0)], .5 + .05 * sparse_time, rtol=0, atol=1e-13)
        np.testing.assert_allclose(hi[(3, 0)], 1.j * (-.75 + .06 * sparse_time), rtol=0, atol=1e-13)
        for h in (hi, hm):
            np.testing.assert_array_equal(h[(2, 0)].imag, 0.)
            np.testing.assert_array_equal(h[(3, 0)].real, 0.)

    def test_selection_sampling_and_repeated_calls(self):
        time, all_modes, _ = self.model(self.x, do_not_align=True)
        selected = [(3, 3), (2, 0)]
        with patch.object(self.model.inspiral_surrogate, '_eval_sur',
                          wraps=self.model.inspiral_surrogate._eval_sur) as evaluate:
            ts, subset, _ = self.model(self.x, mode_list=selected, do_not_align=True)
            self.assertEqual([call.args[1] for call in evaluate.call_args_list], [(2, 2), *selected])
        np.testing.assert_array_equal(ts, time)
        self.assertEqual(list(subset), selected)
        for mode in selected:
            np.testing.assert_array_equal(subset[mode], all_modes[mode])
        _, ell2, _ = self.model(self.x, ellMax=2)
        self.assertEqual(set(ell2), {(2, 2), (2, 0)})
        requested = time[::3].copy()
        returned, sampled, _ = self.model(self.x, mode_list=selected, timesM=requested)
        np.testing.assert_array_equal(returned, requested)
        np.testing.assert_array_equal(requested, time[::3])
        for mode in selected:
            np.testing.assert_allclose(sampled[mode], all_modes[mode][::3], rtol=0, atol=1e-13)
        for options in ({'mode_list': []}, {'mode_list': [(9, 9)]},
                        {'mode_list': [(2, 2), (2, 2)]}, {'ellMax': 4}, {'ellMax': 2.5},
                        {'ellMax': 2, 'mode_list': [(2, 2)]}):
            with self.assertRaises(ValueError):
                self.model(self.x, **options)
        tr, repeated, _ = self.model(self.x, do_not_align=True)
        np.testing.assert_array_equal(tr, time)
        for mode in all_modes:
            np.testing.assert_array_equal(repeated[mode], all_modes[mode])
