import unittest

from app.services.confluence import _page_to_confluence_page


class ConfluenceMetadataTests(unittest.TestCase):
    def test_page_conversion_extracts_creator_and_last_editor_metadata(self):
        page = {
            "id": "123",
            "title": "Code Execution Engine",
            "body": {"storage": {"value": "<p>JavaScript execution docs</p>"}},
            "_links": {"webui": "/spaces/ENG/pages/123"},
            "space": {"key": "ENG"},
            "history": {"createdBy": {"displayName": "Original Author"}},
            "version": {"when": "2026-06-25T10:00:00.000Z", "by": {"displayName": "Last Editor"}},
            "metadata": {"labels": {"results": [{"name": "javascript"}]}},
        }

        result = _page_to_confluence_page(page, "https://example.atlassian.net", fallback_space_key=None)

        self.assertEqual(result.created_by, "Original Author")
        self.assertEqual(result.author, "Last Editor")
        self.assertEqual(result.labels, ["javascript"])


if __name__ == "__main__":
    unittest.main()
