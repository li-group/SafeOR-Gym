"""Focused synthetic tests for the solver-free process renderers."""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from visualization.process import plot_asu, plot_blending, plot_gasu, render_process


class ProcessVisualizationTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_asu_state_and_trace_show_forecast_window(self):
        state = {
            "demand": np.array([[10.0, 11.0, 12.0], [4.0, 5.0, 6.0]]),
            "electricity_prices": np.array([0.10, 0.20, 0.30]),
            "IV": np.array([2.0, 3.0]),
            "products": ["LIN", "LOX"],
        }

        figure, axes = plot_asu(state)
        self.assertEqual(len(axes), 3)
        self.assertIs(figure, axes[0].figure)
        self.assertTrue(axes[0].patches)
        self.assertTrue(any("forecast" in line.get_label() for line in axes[0].lines))

        trace = {
            "states": [
                {**state, "IV": np.array([2.0, 3.0])},
                {**state, "IV": np.array([3.0, 4.0])},
            ],
            "actions": [
                {"production": np.array([1.0, 0.5])},
                {"production": np.array([1.5, 0.75])},
            ],
        }
        figure, axes = plot_asu(trace)
        self.assertEqual(len(axes), 3)
        self.assertTrue(any("production" in line.get_label() for line in axes[2].lines))

    def test_gasu_trace_accepts_flat_actions(self):
        states = [
            {
                "demand": np.array([700.0, 710.0, 720.0]),
                "electricity_price": np.array([0.08, 0.09, 0.10]),
                "TLCM": np.array([0.0, 1.0]),
                "TSLM": np.array([5.0, 10.0]),
                "CDM": np.array([1.0, 1.0]),
            },
            {
                "demand": np.array([705.0, 715.0, 725.0]),
                "electricity_price": np.array([0.081, 0.091, 0.101]),
                "TLCM": np.array([0.0, 0.0]),
                "TSLM": np.array([6.0, 11.0]),
                "CDM": np.array([1.0, 1.0]),
            },
        ]
        trace = {
            "states": states,
            "actions": [
                np.array([0.0, 1.0, 0.5, 0.25, 0.0]),
                np.array([1.0, 0.0, 0.4, 0.30, 0.1]),
            ],
            "compressors": [
                {"comp_id": "C1", "capacity": 500},
                {"comp_id": "C2", "capacity": 250},
            ],
        }

        figure, axes = plot_gasu(trace)
        self.assertEqual(len(axes), 4)
        self.assertTrue(any("forecast" in text.get_text().casefold() for text in axes[0].texts))
        self.assertTrue(any("C1 production" == line.get_label() for line in axes[2].lines))

    def test_blending_state_and_dispatcher(self):
        state = {
            "sources": {"s1": 5.0, "s2": 7.0},
            "blenders": {"j1": 3.0},
            "demands": {"p1": 2.0},
            "properties": {"j1": {"q1": 0.2}},
            "sources_avail": {"s1": {"0": 10.0, "1": 8.0}, "s2": {"0": 6.0, "1": 4.0}},
            "demands_avail": {"p1": {"0": 0.0, "1": 5.0}},
            "t": 0,
        }
        trace = {
            "states": [state, {**state, "t": 1}],
            "actions": [
                {
                    "tau": {"s1": 2.0, "s2": 1.0},
                    "delta": {"p1": 1.0},
                    "source_blend": {"s1": {"j1": 2.0}},
                    "blend_demand": {"j1": {"p1": 1.0}},
                },
                None,
            ],
        }
        figure, axes = plot_blending(trace)
        self.assertEqual(len(axes), 4)
        self.assertTrue(any("forecast" in text.get_text().casefold() for text in axes[1].texts))
        self.assertTrue(any(line.get_label() == "bought" for line in axes[2].lines))

        dispatched_figure, dispatched_axes = render_process(state, kind="blend")
        self.assertEqual(len(dispatched_axes), 4)
        self.assertIs(dispatched_figure, dispatched_axes[0].figure)


if __name__ == "__main__":
    unittest.main()

