import unittest

from app.services.confluence import build_creator_cql
from app.schemas import IngestCreatorRequest


class CreatorIngestionTests(unittest.TestCase):
    def test_build_creator_cql_defaults_to_current_user_across_viewable_spaces(self) -> None:
        cql = build_creator_cql(creator_account_id=None, space_keys=None)

        self.assertEqual(cql, "type = page and creator = currentUser()")

    def test_build_creator_cql_supports_account_id_and_space_filters(self) -> None:
        cql = build_creator_cql(
            creator_account_id="99:27935d01-XXXX-XXXX",
            space_keys=["ENG", "~712020abc"],
        )

        self.assertEqual(
            cql,
            'type = page and creator = "99:27935d01-XXXX-XXXX" and space in ("ENG", "~712020abc")',
        )

    def test_ingest_creator_request_rejects_raw_cql_characters_in_space_keys(self) -> None:
        with self.assertRaises(ValueError):
            IngestCreatorRequest(space_keys=["ENG) or type = blogpost"])


if __name__ == "__main__":
    unittest.main()