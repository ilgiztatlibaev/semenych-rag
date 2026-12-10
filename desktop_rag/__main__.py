"""Standalone entry point; no application, broker or web server is required."""
import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from .config import RagConfig
from .service import RagService


def load_env(path):
    """Load literal KEY=value pairs without shell expansion or overriding env."""
    path = Path(path)
    if not path.exists():
        return
    for number, line in enumerate(path.read_text('utf-8-sig').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if not separator or not key.startswith('RAG_') or not key.replace('_', '').isalnum():
            raise ValueError(f'Invalid RAG environment setting at line {number}')
        if value[:1] in ('"', "'"):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f'Unclosed environment value at line {number}')
            value = value[1:-1]
        os.environ.setdefault(key, value)


async def ask(service, question, *, k=8, budget=24000, max_tokens=1800, client=None, rerank=False):
    from .grounding import build_context, grounded_answer, prompt_messages
    from .local_qwen import LocalQwenClient
    # Match the deployed document demo: dense ANN first, never the older
    # service.search technical-anchor/lexical retrieval path.
    hits = service.search_documents(question, top_k=k, rerank=rerank)['documents']
    if not hits:
        return {'answer': 'Не найдены доступные источники по вопросу.', 'sources': [],
                'proof': [], 'context': {'documents': 0, 'chars': 0}}
    records, sources, info = build_context(service, hits, question, budget=budget)
    result = await (client or LocalQwenClient()).answer(
        prompt_messages(question, records), max_tokens=max_tokens)
    answer, proof = grounded_answer(result['answer'], records)
    return dict(result, answer=answer, proof=proof, sources=sources, context=info)


def parser():
    result = argparse.ArgumentParser(description='Local E5 / Qdrant RAG with source-checked answers')
    result.add_argument('--env', default='.env', help='Literal RAG_* settings file (default: .env)')
    commands = result.add_subparsers(dest='command', required=True)
    for name in ('index', 'search', 'ask', 'status'):
        command = commands.add_parser(name)
        command.add_argument('--corpus', type=Path, help='Only files inside this corpus are available')
        command.add_argument('--state', type=Path, help='Separate metadata/checkpoint directory')
        if name == 'index':
            command.add_argument('--limit', type=int, help='Maximum files in this run')
            command.add_argument('--max-points', type=int, help='Approximate points per file quantum')
            command.add_argument('--time-budget', type=float, help='Approximate seconds per file quantum')
        elif name in ('search', 'ask'):
            command.add_argument('query')
            command.add_argument('-k', type=int, default=8, help='Retrieved documents (1–20)')
            command.add_argument('--rerank', action='store_true', help='Opt in to the local HTTP cross-encoder')
            if name == 'ask':
                command.add_argument('--context-chars', type=int, default=24000)
                command.add_argument('--max-tokens', type=int, default=1800)
    return result


def run(arguments):
    load_env(arguments.env)
    config = RagConfig.from_env()
    config = replace(config, work_root=(arguments.corpus or config.work_root).resolve(),
                     data=(arguments.state or config.data).resolve())
    if not config.work_root.is_dir():
        raise ValueError('Corpus directory does not exist')
    # Check before constructing a backend client or creating state.
    if getattr(arguments, 'k', 8) not in range(1, 21):
        raise ValueError('k must be 1–20')
    if getattr(arguments, 'limit', None) is not None and arguments.limit < 1:
        raise ValueError('limit must be positive')
    if getattr(arguments, 'max_points', None) is not None and arguments.max_points < 1:
        raise ValueError('max-points must be positive')
    if getattr(arguments, 'time_budget', None) is not None and arguments.time_budget <= 0:
        raise ValueError('time-budget must be positive')
    if arguments.command == 'ask' and not 4000 <= arguments.context_chars <= 24000:
        raise ValueError('context-chars must be 4000–24000')
    service = RagService(config)
    try:
        if arguments.command == 'index':
            from .errors import is_backend_failure
            from .sources import discover_files
            report = {'indexed': 0, 'unchanged': 0, 'deferred': 0, 'errors': 0, 'files': []}
            for path in discover_files(config.work_root):
                try:
                    item = service.index_file(path, kind='document',
                        max_points=arguments.max_points, time_budget=arguments.time_budget)
                    key = {'ready': 'indexed', 'unchanged': 'unchanged', 'deferred': 'deferred'}[item['status']]
                    report[key] += 1
                    report['files'].append(dict(item, file=str(path.relative_to(config.work_root))))
                except Exception as error:
                    if is_backend_failure(error):
                        raise
                    report['errors'] += 1
                    report['files'].append({'file': str(path.relative_to(config.work_root)),
                                            'status': 'error', 'error': type(error).__name__})
                if arguments.limit and len(report['files']) >= arguments.limit:
                    break
            return report
        if arguments.command == 'search':
            return service.search_documents(arguments.query, top_k=arguments.k, rerank=arguments.rerank)
        if arguments.command == 'ask':
            return asyncio.run(ask(service, arguments.query, k=arguments.k,
                budget=arguments.context_chars, max_tokens=arguments.max_tokens, rerank=arguments.rerank))
        return service.status()
    finally:
        service.close()


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        result = run(arguments)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if isinstance(result, dict) and result.get('errors') else 0
    except (RuntimeError, ValueError, OSError, PermissionError) as error:
        print(json.dumps({'error': str(error), 'type': type(error).__name__}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
