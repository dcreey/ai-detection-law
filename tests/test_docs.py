"""The published accuracy figures say when they were published and where they come from (lab rules 37 and 38)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize('path, heading', [
    ('README.md', '## Results'),
    ('README.md', '## Partial AI use'),
    ('docs/RESULTS.md', '# Results'),
    ('docs/MODEL_CARD.md', '# Model card'),
])
def test_every_entry_shows_its_date(path, heading):
    """every entry shows its date: the first paragraph under each heading, before any figure, has the date and source."""
    text = (ROOT / path).read_text(encoding='utf-8')
    first = re.split(rf'^{re.escape(heading)}\n\n', text, maxsplit=1, flags=re.M)[1].split('\n\n')[0]
    assert re.search(r'figures first published [A-Z][a-z]+ \d{1,2}, 20\d\d', first)
    assert "Source: this project's own tests" in first
    assert "Stanford's numbers" not in text or 'no date on which they were last checked' in text
