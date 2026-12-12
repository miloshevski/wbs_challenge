"""Small local HTTP backend for the medication knowledge graph explorer.

Standard library only. Binds to 127.0.0.1 by default and serves read-only JSON
APIs over the existing SQLite database and graph exports, plus the static UI.

    .venv/bin/python -m webapp.server --port 8765
"""
import argparse
import json
import mimetypes
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from webapp.kg import DEFAULT_DB, DEFAULT_GRAPH_DIR, GraphIndex, MedicationStore

STATIC_DIR = Path(__file__).resolve().parent / 'static'
MAX_BODY = 64 * 1024


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _ints(value, default, lower, upper):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(lower, min(upper, number))


def _list(params, name):
    values = []
    for raw in params.get(name, []):
        values.extend(item.strip() for item in raw.split(',') if item.strip())
    return values


class App:
    def __init__(self, store):
        self.store = store

    def route(self, method, path, params, body):
        parts = [unquote(part) for part in path.strip('/').split('/')]
        if parts[:1] != ['api']:
            raise ApiError(HTTPStatus.NOT_FOUND, 'Not found')
        parts = parts[1:]
        first = parts[0] if parts else ''
        if method == 'GET' and first == 'health':
            return self.store.summary()
        if method == 'GET' and first == 'search':
            query = (params.get('q') or [''])[0]
            return self.store.search(query, _ints((params.get('limit') or [None])[0], 20, 1, 100))
        if first == 'check':
            if method == 'POST':
                proposed, current = body.get('proposed'), body.get('current') or []
                include = bool(body.get('include_current_pairs', True))
            else:
                proposed = (params.get('proposed') or [''])[0]
                current = _list(params, 'current')
                include = (params.get('include_current_pairs') or ['1'])[0] not in ('0', 'false')
            if not isinstance(current, list) or not all(isinstance(item, str) for item in current):
                raise ApiError(HTTPStatus.BAD_REQUEST, 'current must be a list of product IDs')
            try:
                return self.store.check(proposed, current, include)
            except ValueError as error:
                raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from error
        if method != 'GET' or len(parts) != 2:
            raise ApiError(HTTPStatus.NOT_FOUND, 'Not found')
        key = parts[1]
        lookups = {'product': self.store.product, 'drug': self.store.drug,
                   'interaction': self.store.interaction, 'study': self.store.study}
        if first in lookups:
            found = lookups[first](key)
            if found is None:
                raise ApiError(HTTPStatus.NOT_FOUND, f'Unknown {first}: {key}')
            return found
        if first in ('node', 'neighborhood'):
            graph = self.store.graph
            if graph is None or graph.node(key) is None:
                raise ApiError(HTTPStatus.NOT_FOUND, f'Unknown graph node: {key}')
            if first == 'node':
                return {'node': graph.node(key), 'degree': graph.degree_by_type(key)}
            return graph.neighborhood(
                key, edge_types=set(_list(params, 'edge_types')) or None,
                node_types=set(_list(params, 'node_types')) or None,
                severities=set(_list(params, 'severities')) or None,
                limit_per_type=_ints((params.get('limit') or [None])[0], 40, 1, 300),
                include_sources=(params.get('include_sources') or ['0'])[0] in ('1', 'true'))
        raise ApiError(HTTPStatus.NOT_FOUND, 'Not found')


class Handler(BaseHTTPRequestHandler):
    app = None
    server_version = 'MedKG/1.0'

    def log_message(self, fmt, *args):
        sys.stderr.write('%s %s\n' % (time.strftime('%H:%M:%S'), fmt % args))

    def _send(self, status, payload, content_type='application/json; charset=utf-8'):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def _handle(self, method):
        url = urlparse(self.path)
        if not url.path.startswith('/api/'):
            return self._static(url.path)
        body = {}
        if method == 'POST':
            length = int(self.headers.get('Content-Length') or 0)
            if length > MAX_BODY:
                return self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {'error': 'Request body too large'})
            try:
                body = json.loads(self.rfile.read(length) or b'{}')
            except ValueError:
                return self._send(HTTPStatus.BAD_REQUEST, {'error': 'Invalid JSON body'})
            if not isinstance(body, dict):
                return self._send(HTTPStatus.BAD_REQUEST, {'error': 'JSON body must be an object'})
        try:
            result = self.app.route(method, url.path, parse_qs(url.query), body)
        except ApiError as error:
            return self._send(error.status, {'error': str(error)})
        except Exception as error:  # noqa: BLE001 - report locally, never crash the server
            self.log_error('Unhandled error: %r', error)
            return self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': 'Internal error; see server log'})
        return self._send(HTTPStatus.OK, result)

    def _static(self, path):
        relative = 'index.html' if path in ('', '/') else unquote(path).lstrip('/')
        target = (STATIC_DIR / relative).resolve()
        if STATIC_DIR not in target.parents or not target.is_file():
            return self._send(HTTPStatus.NOT_FOUND, b'Not found', 'text/plain; charset=utf-8')
        content_type = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
        if content_type.startswith('text/') or content_type.endswith('javascript'):
            content_type += '; charset=utf-8'
        return self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_GET(self):
        self._handle('GET')

    def do_HEAD(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')


def build_app(db_path=DEFAULT_DB, graph_dir=DEFAULT_GRAPH_DIR, verify=True):
    graph = GraphIndex(graph_dir, verify=verify)
    return App(MedicationStore(db_path, graph))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--db', default=str(DEFAULT_DB))
    parser.add_argument('--graph-dir', default=str(DEFAULT_GRAPH_DIR))
    parser.add_argument('--skip-checksums', action='store_true', help='Skip graph export checksum verification')
    args = parser.parse_args()
    started = time.time()
    Handler.app = build_app(args.db, args.graph_dir, verify=not args.skip_checksums)
    graph = Handler.app.store.graph
    print(f'Loaded {len(graph.nodes):,} nodes and {len(graph.edges):,} edges in {time.time() - started:.1f}s')
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'Medication KG explorer: http://{args.host}:{args.port}/  (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
