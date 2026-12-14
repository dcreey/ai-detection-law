from fad.text import clean, editlens_windows, grammar_passages, readability

ECF = 'Case 1:20-cv-01234-ABC Document 5 Filed 01/02/20 Page 1 of 9 PageID #: 12'


def test_clean_removes_ecf_header_and_is_idempotent():
    body = ' '.join(['The plaintiff alleges that the defendant breached the contract.'] * 50)
    raw = ECF + '\n' + body + '\n' + ECF.replace('Page 1', 'Page 2') + '\n' + body
    once = clean(raw)
    assert 'PageID' not in once and 'Page 1 of 9' not in once
    assert clean(once) == once                      # regression: a second pass must not delete text
    assert len(once.split()) >= 2 * len(body.split())


def test_editlens_windows_cover_the_end_and_respect_cap():
    words = [f'w{i}' for i in range(1000)]
    ws = editlens_windows(' '.join(words), cap=100)
    assert all(len(w.split()) == 250 for w in ws)
    assert ws[-1].split()[-1] == 'w999'
    assert len(editlens_windows(' '.join(words), cap=3)) == 3
    assert editlens_windows('short text') == ['short text']


def test_grammar_passages_skip_number_heavy_text():
    prose = ' '.join(['The court should deny the motion because the facts are disputed.'] * 40)
    table = ' '.join(['12,345 67.89 2020 0001'] * 120)
    assert len(grammar_passages(prose)) >= 3
    assert len(grammar_passages(table)) == 0


def test_readability_separates_prose_from_ocr_noise():
    prose = ' '.join(['Plaintiff respectfully asks the court to grant leave to amend.'] * 30)
    noise = ' '.join(['^Lb# c^ ^t^at; /3$ 73 ^5"D aJ^ ~~ (^A^£>aJ'] * 30)
    assert readability(prose) > 0.9
    assert readability(noise) < 0.3
