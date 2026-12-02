import csv
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).parents[1]/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

audit=load("audit_data"); importer=load("import_data")

class DataTests(unittest.TestCase):
    def test_audit_counts_each_block_without_row_alignment(self):
        header=["Dates","Open","Close","High","Low","Value","Volume","Number Ticks"]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"TEST.csv"
            with path.open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);w.writerows([["BarTp","Trade"]+[""]*24,[],[],header+[""]+header+[""]+header])
                row=[""]*26;row[0]="1/4/21 9:30";row[9]="#NAME?";row[18]="2021-01-04 09:31:01";w.writerow(row)
                row=[""]*26;row[9]="2021-01-04 09:32:00";w.writerow(row)
            rows=audit.audit_file(path)
            self.assertEqual([r["populated_dates"] for r in rows],[1,2,1])
            self.assertEqual(rows[1]["invalid_dates"],1)
            self.assertEqual(rows[2]["off_minute_dates"],1)

    def test_archive_rejects_traversal_and_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);archive=folder/"input.zip";dest=folder/"raw"
            with zipfile.ZipFile(archive,"w") as z:z.writestr("../escape.csv","data")
            with self.assertRaises(ValueError):importer.import_archive(archive,dest)
            with zipfile.ZipFile(archive,"w") as z:z.writestr("A.csv","data")
            self.assertEqual(importer.import_archive(archive,dest),1)
            with self.assertRaises(FileExistsError):importer.import_archive(archive,dest)
