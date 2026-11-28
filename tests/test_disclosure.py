"""Synthetic-only tests for safe publication of utility results."""
import unittest
import numpy as np
import pandas as pd
from weatherlatent.disclosure import public_metrics


class DisclosureTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({'MAE':[20.,18.],'MSE':[900.,810.],'MAPE':[5.,4.5],'CRPS':[10.,9.]},index=['World base','WeatherLatent'])

    def test_independent_metric_reference(self):
        table=public_metrics(self.fixture(),'dataset_a')
        np.testing.assert_array_equal(table.loc['RSSM',['MAE','MSE','MAPE','CRPS']].to_numpy(float),np.full(4,100.))
        np.testing.assert_array_equal(table.loc['WeatherLatent',['MAE','MSE','MAPE','CRPS']].to_numpy(float),np.full(4,90.))
        self.assertEqual(set(table.scale),{'RSSM-relative index (100)'})

    def test_indices_invariant_to_load_scale(self):
        raw=self.fixture();scaled=raw.copy();scaled.MAE*=71;scaled.CRPS*=71;scaled.MSE*=71**2
        pd.testing.assert_frame_equal(public_metrics(raw,'dataset_b'),public_metrics(scaled,'dataset_b'))

    def test_refuse_unreferenced_utility_export(self):
        with self.assertRaises(ValueError):public_metrics(self.fixture().iloc[1:],'dataset_a')
        invalid=self.fixture();invalid.loc['World base','CRPS']=0
        with self.assertRaises(ValueError):public_metrics(invalid,'dataset_a')

    def test_public_data_keep_original_units(self):
        raw=self.fixture();table=public_metrics(raw,'caiso')
        np.testing.assert_array_equal(table.loc['RSSM',['MAE','MSE','MAPE','CRPS']].to_numpy(float),raw.iloc[0].to_numpy(float))


if __name__=='__main__':unittest.main()
