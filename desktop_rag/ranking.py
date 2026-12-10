"""Bounded, domain-independent candidate ranking after vector retrieval."""
from collections import Counter
import math
import re

_WORDS = re.compile(r'[a-zа-яё0-9]+', re.I)
_STOP = set('''а и но или в во на над под по к ко с со из от до за для при у о об обо
    что как какой какая какие какого какой-то кто где когда почему зачем это этот эта эти
    он она они мы вы мне нам вам его ее их ли же бы не нет да есть был была были будет
    должен должна должны нужно надо требуется необходимо можно пожалуйста ответь ответьте
    коротко кратко подробно укажи укажите назови покажи объясни расскажи источник источники
    пункт пункта пункте номер технического техническое задания задание вопрос вопросу
    документ документа документе документы переданных фрагментах найди найти самом сам'''.split())
_FORMATS = {'pdf', 'doc', 'docx', 'xls', 'xlsx', 'csv', 'json', 'http', 'https', 'www', 'txt'}


def technical_anchors(query):
    values = re.findall(r'(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]{2,}|(?<![А-ЯЁа-яё])[А-ЯЁ]{3,}|(?<!\d)\d{3,}(?!\d)', query)
    result = []
    for value in values:
        value = value.casefold().replace('ё', 'е')
        if value in _FORMATS or value.isdigit() and len(value) == 4 and 1900 <= int(value) <= 2099:
            continue
        if value not in result:
            result.append(value)
    return result[:4]


def tokens(text):
    return [word for word in _WORDS.findall(text.casefold().replace('ё', 'е')) if len(word) > 1 and word not in _STOP]


def lexical_scores(query, candidates):
    terms = list(dict.fromkeys(tokens(query)))
    if not terms:
        return [0.0] * len(candidates)
    counters = [Counter(tokens(item['text'])) for item in candidates]
    title_tokens = [set(tokens(item.get('title', ''))) for item in candidates]
    frequencies = {term: sum(term in counter for counter in counters) for term in terms}
    anchors = set(technical_anchors(query))
    result = []
    for counter, title in zip(counters, title_tokens):
        score = 0.0
        for term in terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            idf = math.log1p((len(candidates) + 1) / (frequency + 1))
            body = math.log1p(min(counter[term], 4))
            score += idf * (body + (0.18 if term in title else 0)) * (1.7 if term in anchors else 1)
        result.append(score)
    return result


def rerank(query, candidates, encoder, backend='lexical'):
    if not candidates or backend == 'none':
        return candidates
    lexical = lexical_scores(query, candidates)
    if backend == 'http':
        scores = encoder.rerank(query, [(item.get('title', '')[:180] + '\n' + item['text']) for item in candidates])
        ordered = sorted(range(len(candidates)), key=lambda index: (scores[index], lexical[index], candidates[index].get('score') or 0), reverse=True)
        name = getattr(encoder, 'reranker_identity', 'local_cross_encoder')
    else:
        # Rare identifier coverage rescues topic-bearing passages from generic boilerplate.
        dense = [item.get('score') or 0 for item in candidates]
        low, high, lexical_max = min(dense), max(dense), max(lexical)
        scores = [(0.4 * ((dense[index] - low) / (high - low) if high > low else 0.5)
                   + 0.6 * lexical[index] / lexical_max) if lexical_max else dense[index]
                  for index in range(len(candidates))]
        ordered = sorted(range(len(candidates)), key=lambda index: scores[index], reverse=True)
        name = 'candidate_idf_dense_fusion_v1'
    return [dict(candidates[index], rerank_score=scores[index], rerank_rank=rank + 1, reranker=name)
            for rank, index in enumerate(ordered)]
