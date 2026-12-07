import tempfile
import unittest
from pathlib import Path

from config.dataset_registry import (REGISTRY, DatasetSpec, FileSpec, RowFilter, get_dataset,
                                     iter_file_specs)
from config.settings import PROJECT_ROOT, get_settings
from src.ingestion import integrity, loaders, registry_loader

FORBIDDEN = ("os." + "path", "os." + "listdir", "os." + "walk", "import " + "glob", "glob." + "glob",
             "scan" + "dir", "rglob(", ".glob(", "iterdir(")


def make_dataset(folder, file_spec):
    return DatasetSpec(
        dataset_id="tmp", name="Tmp", folder=folder, file_format="csv", category="test",
        cricket_format="T20", competition="none", gender_scope="n/a", granularity="row",
        has_ball_by_ball=False, date_coverage="n/a", date_coverage_source="n/a",
        files=(file_spec,), relationships=(), analytical_uses=())


def make_file(**kw):
    base = dict(key="t", filename="t.csv", granularity="row", description="d",
                expected_columns=("id", "league", "when"), required_columns=("id", "league"))
    base.update(kw)
    return FileSpec(**base)


class TestPathsAndRegistry(unittest.TestCase):
    def test_dataset_folders_are_explicit(self):
        expected = {"test", "ipl", "odi", "odi_wc", "t20i", "t20_wc", "venues"}
        self.assertEqual(set(REGISTRY), expected)
        for dataset in REGISTRY.values():
            self.assertEqual(dataset.folder, get_settings().datasets_dir / dataset.dataset_id)

    def test_every_registered_file_exists(self):
        count = 0
        for dataset, spec in iter_file_specs():
            path = dataset.path_of(spec.key)
            self.assertTrue(path.is_file(), f"missing {path}")
            count += 1
        self.assertEqual(count, 32)

    def test_registry_integrity(self):
        for dataset, spec in iter_file_specs():
            expected = set(spec.expected_columns)
            self.assertTrue(set(spec.required_columns) <= expected, spec.key)
            self.assertTrue(set(spec.id_columns) <= expected, spec.key)
            if spec.date_column:
                self.assertIn(spec.date_column, expected)
            if spec.row_filter:
                self.assertIn(spec.row_filter.column, expected)
            self.assertTrue(spec.granularity and spec.description)
        for dataset in REGISTRY.values():
            names = [f.filename for f in dataset.files]
            keys = [f.key for f in dataset.files]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len(keys), len(set(keys)))

    def test_accessors(self):
        self.assertEqual(get_dataset("odi").file("deliveries").filename, "ODI_ball_by_ball_updated.csv")
        with self.assertRaises(KeyError):
            get_dataset("nope")
        with self.assertRaises(KeyError):
            get_dataset("ipl").file("nope")

    def test_schema_access(self):
        schema = registry_loader.schema_of("ipl", "matches")
        self.assertIn("league", schema["required"])
        self.assertIn("league", schema["expected"])
        self.assertNotIn("league", schema["optional"])

    def test_no_forbidden_calls_in_source(self):
        for folder in ("config", "src", "scripts"):
            for path in (PROJECT_ROOT / folder).rglob("*.py"):
                text = path.read_text(encoding="utf-8")
                for token in FORBIDDEN:
                    self.assertNotIn(token, text, f"{token} in {path.name}")


class TestLoaderSynthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        loaders.clear_cache()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text, encoding="utf-8"):
        (self.folder / "t.csv").write_text(text, encoding=encoding)

    def test_load_ok(self):
        self.write("id,league,when\n1,IPL,2020-01-01\n2,WPL,2021-01-01\n")
        spec = make_file()
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual((result.status, result.rows, result.columns), ("loaded", 2, 3))
        self.assertTrue(result.schema.ok)

    def test_missing_file_reports_error(self):
        spec = make_file()
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual(result.status, "failed")
        self.assertIn("file not found", result.error)
        with self.assertRaises(loaders.LoaderError):
            loaders.load_file(make_dataset(self.folder, spec), spec, strict=True)

    def test_missing_required_column(self):
        self.write("id,when\n1,2020-01-01\n")
        spec = make_file()
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.schema.missing_required, ("league",))

    def test_unexpected_and_optional_columns(self):
        self.write("id,league,extra\n1,IPL,x\n")
        spec = make_file()
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual(result.status, "loaded")
        self.assertEqual(result.schema.unexpected, ("extra",))
        self.assertEqual(result.schema.missing_optional, ("when",))

    def test_encoding_fallback(self):
        self.write("id,league,when\n1,Zoë,2020-01-01\n", encoding="latin-1")
        spec = make_file()
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual(result.status, "loaded")
        self.assertEqual(result.encoding, "latin-1")

    def test_nrows_usecols_and_dtypes(self):
        self.write("id,league,when\n001,IPL,a\n002,IPL,b\n003,WPL,c\n")
        spec = make_file(dtypes={"id": "str"})
        dataset = make_dataset(self.folder, spec)
        result = loaders.load_file(dataset, spec, nrows=2, usecols=("id", "league"))
        self.assertEqual(result.rows, 2)
        self.assertEqual(result.df["id"].tolist(), ["001", "002"])

    def test_row_filter(self):
        self.write("id,league,when\n1,IPL,a\n2,WPL,b\n3,IPL,c\n")
        spec = make_file(row_filter=RowFilter("league", ("IPL",), "ipl"))
        result = loaders.load_file(make_dataset(self.folder, spec), spec)
        self.assertEqual(len(loaders.apply_row_filter(result.df, spec)), 2)
        self.assertEqual(result.rows, 3)

    def test_cache_and_chunks(self):
        self.write("id,league,when\n1,IPL,a\n2,WPL,b\n3,IPL,c\n")
        spec = make_file()
        dataset = make_dataset(self.folder, spec)
        first = loaders.load_file(dataset, spec)
        second = loaders.load_file(dataset, spec)
        self.assertIs(second.df, first.df)
        self.assertEqual(second.seconds, 0.0)
        chunks = list(loaders.iter_chunks(dataset, spec, chunksize=2))
        self.assertEqual([len(c) for c in chunks], [2, 1])


class TestRealData(unittest.TestCase):
    def test_header_matches_expected_for_every_file(self):
        for dataset, spec in iter_file_specs():
            header = loaders.read_header(dataset, spec)
            self.assertEqual(tuple(header), spec.expected_columns, f"{dataset.dataset_id}.{spec.key}")

    def test_sample_load_every_file(self):
        for result in registry_loader.load_all(nrows=500):
            self.assertEqual(result.status, "loaded", f"{result.dataset_id}.{result.file_key} {result.error}")
            self.assertTrue(result.schema.ok)

    def test_men_only_does_not_alter_cached_raw(self):
        registry_loader.load("ipl", "teams_season", men_only=True)
        self.assertEqual(registry_loader.load("ipl", "teams_season").rows, 186)

    def test_men_only_counts(self):
        self.assertEqual(registry_loader.load("ipl", "matches", men_only=True).rows, 1243)
        self.assertEqual(registry_loader.load("t20_wc", "matches", men_only=True).rows, 334)
        self.assertEqual(registry_loader.load("ipl", "matches").rows, 1331)

    def test_ipl_filter_removes_every_wpl_row(self):
        df = registry_loader.load("ipl", "batting", men_only=True).df
        self.assertEqual(set(df["league"]), {"IPL"})

    def test_raw_files_unchanged(self):
        self.assertTrue(integrity.verify_manifest()["intact"])

    def test_unknown_dataset_raises(self):
        with self.assertRaises(KeyError):
            registry_loader.load("nope", "x")


if __name__ == "__main__":
    unittest.main()
