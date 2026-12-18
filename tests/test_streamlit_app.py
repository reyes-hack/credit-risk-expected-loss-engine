import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data_loader import FEATURES

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def fake_prediction(profile):
    assert set(profile) == set(FEATURES)
    if profile["MonthlyIncome"] is None:
        return pd.DataFrame([{
            "PD": 0.1, "decil_riesgo": 8, "banda_riesgo": "Alto",
            "advertencias": "Valores faltantes (se imputan): MonthlyIncome",
        }])
    if profile["RevolvingUtilizationOfUnsecuredLines"] > 1:
        return pd.DataFrame([{
            "PD": 0.7, "decil_riesgo": 10, "banda_riesgo": "Muy Alto",
            "advertencias": "Utilización superior a 100 %",
        }])
    return pd.DataFrame([{
        "PD": 0.02, "decil_riesgo": 2, "banda_riesgo": "Bajo",
        "advertencias": "Sin advertencias",
    }])


class StreamlitAppTests(unittest.TestCase):
    def test_glossary_and_author_are_visible(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertIn("Glosario", app.expander[0].label)
        glossary = app.expander[0].markdown[0].value
        for term in ("PD", "EAD", "LGD", "EL", "Decil"):
            self.assertIn(term, glossary)
        self.assertTrue(any("Angel Espinoza Reyes" in item.value for item in app.markdown))
        self.assertFalse(app.exception)

    @patch("src.predict.predict_records", side_effect=fake_prediction)
    def test_examples_assumptions_and_stale_results(self, predict):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        app.button[2].click().run()
        self.assertEqual(app.metric[0].value, "2.00%")
        self.assertEqual(app.metric[2].value, "90.00")
        app.number_input(key="ead").set_value(20000.0)
        app.slider(key="lgd_pct").set_value(50).run()
        self.assertEqual(app.metric[2].value, "200.00")
        self.assertEqual(predict.call_count, 1)
        app.button[1].click().run()
        self.assertEqual(len(app.metric), 0)
        app.button[2].click().run()
        self.assertEqual(app.metric[1].value, "10 / Muy Alto")
        self.assertIn("Utilización", app.warning[-1].value)
        app.number_input(key="income").set_value(3000.0).run()
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("perfil cambió" in message.value for message in app.info))
        self.assertFalse(app.exception)

    @patch("src.predict.predict_records", side_effect=fake_prediction)
    def test_missing_values_are_forwarded_and_displayed(self, predict):
        app = AppTest.from_file(str(APP)).run()
        app.checkbox(key="missing_income").check().run()
        self.assertTrue(app.number_input(key="income").disabled)
        app.checkbox(key="missing_dependents").check().run()
        app.button[2].click().run()
        self.assertIsNone(predict.call_args.args[0]["MonthlyIncome"])
        self.assertIsNone(predict.call_args.args[0]["NumberOfDependents"])
        self.assertIn("MonthlyIncome", app.warning[-1].value)
        self.assertFalse(app.exception)

    @patch("src.predict.predict_records", side_effect=FileNotFoundError("missing model"))
    def test_missing_model_is_reported(self, _predict):
        app = AppTest.from_file(str(APP)).run()
        app.button[2].click().run()
        self.assertIn("missing model", app.error[0].value)
        self.assertEqual(len(app.metric), 0)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
