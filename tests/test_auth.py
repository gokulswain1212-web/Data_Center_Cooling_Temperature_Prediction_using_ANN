import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import auth  # noqa: E402


class DashboardAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {
                "DASHBOARD_USERNAME": "test user",
                "DASHBOARD_PASSWORD_HASH": auth.create_password_hash("test-pass"),
            },
            clear=False,
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()

    def test_password_hash_verification_and_session_revocation(self):
        self.assertTrue(auth.verify_credentials("test user", "test-pass"))
        self.assertFalse(auth.verify_credentials("test user", "incorrect"))
        self.assertFalse(auth.verify_credentials("other user", "test-pass"))

        token = auth.create_session("test user")
        self.assertTrue(auth.is_valid_session(token))
        auth.revoke_session(token)
        self.assertFalse(auth.is_valid_session(token))

    def test_missing_auth_configuration_fails_closed(self):
        with patch.dict(
            os.environ,
            {"DASHBOARD_USERNAME": "", "DASHBOARD_PASSWORD_HASH": ""},
        ):
            with self.assertRaises(auth.AuthenticationConfigurationError):
                auth.verify_credentials("test user", "test-pass")


if __name__ == "__main__":
    unittest.main()
