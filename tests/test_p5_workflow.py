import unittest
from pathlib import Path
from unittest.mock import patch

import p5_workflow


class EvaluationWorkflowTests(unittest.TestCase):
    def test_evaluation_forwards_panel_predictions_and_final_test_flag(self):
        features, splits, panel = map(Path, ('features.csv', 'splits.csv', 'panel.csv'))
        predictions = [Path('linear.csv'), Path('tree.csv')]
        output = Path('evaluation')
        with patch.object(p5_workflow, 'command') as command:
            p5_workflow.evaluate(features, splits, predictions, output,
                                 plots=False, include_test=True, panel=panel)
        command.assert_called_once_with(
            p5_workflow.ROOT / 'p5_validation_evaluation.py', 'evaluate',
            '--features', features, '--splits', splits, '--predictions', *predictions,
            '--output', output, '--panel', panel, '--include-test',
        )

    def test_default_evaluation_requests_plots_and_keeps_final_test_locked(self):
        with patch.object(p5_workflow, 'command') as command:
            p5_workflow.evaluate(Path('features.csv'), Path('splits.csv'),
                                 [Path('predictions.csv')], Path('evaluation'))
        args = command.call_args.args
        self.assertIn('--plots', args)
        self.assertNotIn('--include-test', args)
        self.assertNotIn('--panel', args)


if __name__ == '__main__':
    unittest.main()
