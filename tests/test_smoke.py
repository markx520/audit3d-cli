import subprocess
import sys
import unittest


class TestAudit3DCli(unittest.TestCase):
    def test_synthetic_self_test_passes(self) -> None:
        r = subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, 'src'); from audit3d_cli.cli import main; raise SystemExit(main(['test']))"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, msg=r.stdout + "\n" + r.stderr)
        self.assertIn("AUDIT3D_ALL_TESTS_OK", r.stdout)
        self.assertIn("WATERMARK_TEST_OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
