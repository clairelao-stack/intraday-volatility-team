import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import p5_workflow
from p5_validation_evaluation import EPSILON, training_context, write_csv


class FixtureHistoryTests(unittest.TestCase):
    def test_extracted_history_preserves_market_context_and_unlabeled_peers(self):
        train, validation = '2021-05-03T14:00:00+00:00', '2021-05-04T14:00:00+00:00'
        features = [dict(asset=asset, timestamp=timestamp, horizon=5, y_log=-5.,
                         target_end=timestamp.replace('14:00:', '14:05:'))
                    for asset, timestamp in [('A', train), ('B', train), ('C', validation)]]
        splits = [dict(row, fold='may__loao_C',
                       split='train' if row['timestamp'] == train else 'validation')
                  for row in features]
        rows = [dict(asset=asset, timestamp=timestamp, horizon=5,
                     baseline_pred_log=math.log(rv + EPSILON))
                for timestamp in (train, validation)
                for asset, rv in [('A', .1), ('B', .3), ('C', .9)]]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / 'source_panel.csv'
            write_csv(source, rows)
            history, _ = p5_workflow._fixture_history(output, source, splits)
            original = training_context(features, splits, panel=source)
            extracted = training_context(features, splits, panel=history)
        self.assertEqual(original['market_mean'], extracted['market_mean'])
        self.assertEqual(original['regimes'], extracted['regimes'])

    def test_evaluation_uses_pinned_history_even_if_source_panel_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / 'source_panel.csv'
            timestamp = '2021-05-03T14:00:00+00:00'
            rows = [dict(asset=asset, timestamp=timestamp, horizon=5,
                         baseline_pred_log=value)
                    for asset, value in [('A', '-5'), ('B', '-4')]]
            write_csv(source, rows)
            splits = [dict(asset='A', timestamp=timestamp, horizon=5)]
            history, provenance = p5_workflow._fixture_history(output, source, splits)
            self.assertEqual(len(history.read_text().splitlines()), 3)
            (output / 'fixture.json').write_text(json.dumps({'market_history': provenance}))
            source.write_text('changed source')

            with patch.object(p5_workflow, 'command') as command:
                p5_workflow.evaluate(output / 'features.csv', output / 'splits.csv',
                                     [output / 'predictions.csv'], output / 'evaluation', plots=False)
            self.assertEqual(command.call_args.args[-2:], ('--panel', history))

            history.write_text('changed history')
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                p5_workflow.evaluate(output / 'features.csv', output / 'splits.csv',
                                     [output / 'predictions.csv'], output / 'evaluation', plots=False)


if __name__ == '__main__':
    unittest.main()
