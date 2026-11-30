import tempfile
import unittest
from pathlib import Path
import pandas as pd
from crashlens.data import prepare_crashes
from crashlens.analysis import analyze
from crashlens.modeling import train_and_evaluate
from crashlens.integrated import integrate

class FinalWorkflowTests(unittest.TestCase):
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw.csv'; prepared = root / 'prepared.csv'; outputs = root / 'outputs'
            rows = []
            for i in range(80):
                rows.append(dict(crash_record_id=f'crash-{i}', crash_date=(pd.Timestamp('2024-01-01') + pd.Timedelta(hours=i*13)).isoformat(), posted_speed_limit=30, weather_condition='RAIN' if i%3==0 else 'CLEAR', lighting_condition='DAYLIGHT', roadway_surface_cond='WET' if i%3==0 else 'DRY', intersection_related_i='Y', injuries_total=int(i%3==0), latitude=41.88+(i%2)*0.02, longitude=-87.63))
            pd.DataFrame(rows + [rows[0]]).to_csv(raw,index=False)
            self.assertEqual(prepare_crashes(raw, prepared), 80)
            self.assertEqual(analyze(prepared, outputs/'eda', 2)['rows'],80)
            self.assertTrue((outputs/'eda'/'location_patterns.png').exists())
            combos = pd.read_csv(outputs/'eda'/'time_weather_location.csv')
            self.assertTrue(combos.crashes.ge(2).all())
            metrics = train_and_evaluate(prepared, outputs, 0)
            self.assertIn('accuracy',metrics['models']['random_forest'])
            self.assertEqual(len(pd.read_csv(outputs/'feature_importance.csv')),18)
            vehicles = root/'vehicles.csv'; people = root/'people.csv'
            pd.DataFrame({'CRASH_RECORD_ID':['crash-0','crash-0','crash-1']}).to_csv(vehicles,index=False)
            pd.DataFrame({'crash_record_id':['crash-0','crash-0','crash-0','crash-2']}).to_csv(people,index=False)
            quality = integrate(raw,vehicles,people,outputs/'related')
            self.assertEqual(quality['vehicle_records']['matched_crashes'],2)
            merged = pd.read_csv(outputs/'related'/'related_crash_counts.csv')
            self.assertEqual(len(merged),80)
            self.assertEqual(merged.loc[merged.crash_record_id.eq('crash-0'),'person_records'].iloc[0],3)
            self.assertTrue((outputs/'model_comparison.png').exists())
            self.assertTrue((outputs/'feature_importance.png').exists())

if __name__ == '__main__':
    unittest.main()