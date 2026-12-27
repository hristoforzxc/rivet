"""Controller-only path overrides never become model instructions or child secrets."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from bench import native


class PeerSettingTests(unittest.TestCase):
    def test_resolve_explicit_location_and_fallback(self):
        root = Path.cwd().resolve()
        default = root / 'default'
        custom = root / 'native clients' / 'agent.exe'
        with patch.dict(os.environ, RIVET_AGENT_PATH=''):
            self.assertEqual(native._installation('RIVET_AGENT_PATH', default), default)
            os.environ['RIVET_AGENT_PATH'] = str(custom)
            self.assertEqual(native._installation('RIVET_AGENT_PATH', default), custom)
            os.environ['RIVET_AGENT_PATH'] = './local.exe'
            with self.assertRaisesRegex(ValueError, 'absolute path'):
                native._installation('RIVET_AGENT_PATH', default)

    def test_identity_reports_all_missing_executables_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / 'missing'
            with patch.multiple(native, _PYTHON=missing, _GIT=missing, _OPENCODE=missing, _RG=missing):
                with self.assertRaises(RuntimeError) as exc:
                    native.identity()
                for name in ('RIVET_OPENCODE_EXE', 'RIVET_FREEHAND_ROOT', 'RIVET_GIT_ROOT', 'RIVET_RG_EXE'):
                    self.assertIn(name, str(exc.exception))
                self.assertNotIn(str(missing), str(exc.exception))
