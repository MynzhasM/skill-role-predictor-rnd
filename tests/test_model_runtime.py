"""Software smoke tests. Mock data below are for testing code only, not evidence."""
from pathlib import Path
import unittest

from model_runtime import parse_skills, predict_roles
from research_pipeline.run_experiment import ROLE_NAMES, fit_models
import pandas as pd


class TestModelRuntime(unittest.TestCase):
    def test_comma_and_newline_input(self):
        self.assertEqual(parse_skills('Python, SQL; Python\nPandas'), ('pandas', 'python', 'sql'))

    def test_role_cues_removed(self):
        self.assertEqual(parse_skills('Backend, Python, Docker'), ('docker', 'python'))

    def test_real_ml_pipeline_makes_prediction(self):
        # Tiny synthetic fixture tests execution of scikit-learn's real model.
        # These rows are NOT the research dataset and are NOT used for reported scores.
        examples = [
            ('python', 'pandas', 'sql'), ('python', 'tableau', 'excel'),
            ('javascript', 'react', 'css'), ('typescript', 'react', 'html'),
        ]
        rows = pd.DataFrame({
            'raw': examples,
            'normalized': examples,
            'role': ['Data analysis', 'Data analysis', 'Frontend development', 'Frontend development'],
        })
        models = fit_models(rows)
        out = predict_roles(models, 'Python, Pandas, SQL', 'raw')
        self.assertIn(out['role'], set(rows['role']))
        self.assertEqual(len(out['ranking']), 2)
        self.assertAlmostEqual(sum(p for _, p in out['ranking']), 1., places=6)


if __name__ == '__main__':
    unittest.main()
