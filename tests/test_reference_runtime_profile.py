"""Unit coverage for fail-closed numerical-profile validation (no model loads)."""
import contextlib
import io
import unittest
from pathlib import Path
import importlib.util

spec=importlib.util.spec_from_file_location("reference_runtime_profile",Path(__file__).with_name("reference_runtime_profile.py"))
profile=importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class ReferenceRuntimeProfileTests(unittest.TestCase):
    def rows(self):
        flags=" ".join(sorted(profile.REQUIRED_FLAGS))
        return [{"processor":str(i),"model name":"fixture","flags":flags} for i in (0,1)]

    def test_supported_cpu(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(profile.verify_cpu(self.rows(),{0,1},"x86_64")["missing_flags"],[])

    def test_reject_incompatible_second_cpu(self):
        rows=self.rows()
        rows[1]["flags"]=rows[1]["flags"].replace("avx512f ","")
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,"REFERENCE_ENVIRONMENT_UNSUPPORTED"):
            profile.verify_cpu(rows,{0,1},"x86_64")

    def test_reject_missing_cpu(self):
        with self.assertRaises(RuntimeError):
            profile.verify_cpu(self.rows(),{0,1,2},"x86_64")

    def pools(self):
        return [{"internal_api":"openblas","architecture":"SkylakeX","num_threads":2,"version":v}
                for v in sorted(profile.EXPECTED_BLAS)]+[{"user_api":"openmp","num_threads":2}]

    def test_pools_and_mismatch(self):
        profile.verify_pools(self.pools())
        bad=self.pools()
        bad[0]["architecture"]="Haswell"
        with self.assertRaisesRegex(RuntimeError,"SkylakeX"):
            profile.verify_pools(bad)
        bad=self.pools()
        bad[1]["num_threads"]=1
        with self.assertRaises(RuntimeError):
            profile.verify_pools(bad)


if __name__=="__main__":
    unittest.main()
