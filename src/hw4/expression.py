"""Exact arithmetic for model-generated expressions; never accepts problem data.

See README.md for the complete grammar and limits. Every public call runs in a
fresh, deadline-limited process. No Python code from the expression is run.
"""
import ast
import math
import multiprocessing as mp
import re
from fractions import Fraction

from .answers import canonical

MAX_LENGTH = 512
MAX_NODES = 128
MAX_DEPTH = 24
MAX_BITS = 2048
MAX_EXPONENT = 32
MAX_DECIMAL_PLACES = 256
MAX_ROUND_PLACES = 12
DEFAULT_TIMEOUT = 5.0
_NUMBER = re.compile(r'(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z')
_MODES = {'half_even', 'half_up', 'floor', 'ceiling', 'toward_zero'}


class _Failure(Exception):
    def __init__(self, kind):
        self.kind = kind


def _require(condition, kind):
    if not condition:
        raise _Failure(kind)


def _bound(value):
    _require(value.numerator.bit_length() <= MAX_BITS and value.denominator.bit_length() <= MAX_BITS, 'resource_limit')
    return value


def _growth(*values):
    _require(sum(values) <= MAX_BITS, 'resource_limit')


def _integer(value):
    _require(value.denominator == 1, 'noninteger_operand')
    return value.numerator


def _calculate(source, representation):
    _require(isinstance(source, str) and 0 < len(source) <= MAX_LENGTH, 'resource_limit')
    # Check nesting before calling the parser, including redundant parentheses.
    depth = 0
    for char in source:
        if char == '(':
            depth += 1
            _require(depth <= MAX_DEPTH, 'resource_limit')
        elif char == ')':
            depth -= 1
            _require(depth >= 0, 'syntax')
    _require(depth == 0, 'syntax')
    try:
        tree = ast.parse(source, mode='eval')
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise _Failure('syntax') from None
    nodes = list(ast.walk(tree))
    _require(len(nodes) <= MAX_NODES, 'resource_limit')

    def visit(node, level=0):
        _require(level <= MAX_DEPTH, 'resource_limit')
        if isinstance(node, ast.Constant):
            literal = ast.get_source_segment(source, node)
            _require(type(node.value) in (int, float) and literal is not None and _NUMBER.fullmatch(literal), 'syntax')
            # Construct from the original text, never from a binary float.
            return _bound(Fraction(literal))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = visit(node.operand, level + 1)
            return x if isinstance(node.op, ast.UAdd) else -x
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left, level + 1), visit(node.right, level + 1)
            an, ad, bn, bd = (a.numerator.bit_length(), a.denominator.bit_length(), b.numerator.bit_length(), b.denominator.bit_length())
            if isinstance(node.op, (ast.Add, ast.Sub)):
                _require(max(an + bd, bn + ad) + 1 <= MAX_BITS and ad + bd <= MAX_BITS, 'resource_limit')
                return _bound(a + b if isinstance(node.op, ast.Add) else a - b)
            if isinstance(node.op, ast.Mult):
                _growth(an, bn); _growth(ad, bd)
                return _bound(a * b)
            if isinstance(node.op, ast.Div):
                _require(b != 0, 'division_by_zero')
                _growth(an, bd); _growth(ad, bn)
                return _bound(a / b)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                x, y = _integer(a), _integer(b)
                _require(y != 0, 'division_by_zero')
                return _bound(Fraction(x // y if isinstance(node.op, ast.FloorDiv) else x % y))
            if isinstance(node.op, ast.Pow):
                exponent = _integer(b)
                _require(abs(exponent) <= MAX_EXPONENT, 'resource_limit')
                _require(a != 0 or exponent > 0, 'invalid_operation')
                _require(an * abs(exponent) <= MAX_BITS and ad * abs(exponent) <= MAX_BITS, 'resource_limit')
                return _bound(a ** exponent)
            raise _Failure('syntax')
        if isinstance(node, ast.Call):
            _require(isinstance(node.func, ast.Name) and not node.keywords, 'syntax')
            name = node.func.id
            if name == 'round':
                _require(len(node.args) == 3 and isinstance(node.args[2], ast.Name) and node.args[2].id in _MODES, 'syntax')
                x = visit(node.args[0], level + 1)
                places = _integer(visit(node.args[1], level + 1))
                _require(0 <= places <= MAX_ROUND_PLACES, 'resource_limit')
                scale = 10 ** places
                _growth(x.numerator.bit_length(), scale.bit_length())
                numerator = x.numerator * scale
                magnitude, remainder = divmod(abs(numerator), x.denominator)
                mode = node.args[2].id
                if mode in ('half_even', 'half_up'):
                    twice = remainder * 2
                    increment = twice > x.denominator or (twice == x.denominator and (mode == 'half_up' or magnitude % 2 == 1))
                elif mode == 'floor': increment = numerator < 0 and remainder != 0
                elif mode == 'ceiling': increment = numerator > 0 and remainder != 0
                else: increment = False
                rounded = (magnitude + int(increment)) * (-1 if numerator < 0 else 1)
                return _bound(Fraction(rounded, scale))
            _require(name in {'gcd', 'lcm', 'abs', 'min', 'max'}, 'syntax')
            _require((len(node.args) == 1 if name == 'abs' else 2 <= len(node.args) <= 16), 'syntax')
            args = [visit(arg, level + 1) for arg in node.args]
            if name == 'abs': return abs(args[0])
            if name == 'min': return min(args)
            if name == 'max': return max(args)
            integers = [_integer(x) for x in args]
            if name == 'gcd': return Fraction(math.gcd(*integers))
            result = 1
            for integer in integers:
                if result == 0 or integer == 0: result = 0; continue
                reduced = result // math.gcd(result, integer)
                _growth(abs(reduced).bit_length(), abs(integer).bit_length())
                result = abs(reduced * integer)
            return _bound(Fraction(result))
        raise _Failure('syntax')

    value = visit(tree.body)
    if representation == 'integer':
        return canonical(str(_integer(value)))
    if representation == 'fraction':
        return canonical(f'{value.numerator}/{value.denominator}')
    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0: denominator //= 2; twos += 1
    while denominator % 5 == 0: denominator //= 5; fives += 1
    _require(denominator == 1, 'nonterminating_decimal')
    places = max(twos, fives)
    _require(places <= MAX_DECIMAL_PLACES, 'resource_limit')
    scaled = abs(value.numerator) * (10 ** places) // value.denominator
    digits = str(scaled).zfill(places + 1)
    text = ('-' if value < 0 else '') + (digits[:-places] + '.' + digits[-places:] if places else digits)
    return canonical(text)


def _worker(connection, source, representation):
    try:
        connection.send({'answer': _calculate(source, representation)})
    except _Failure as exc:
        connection.send({'error': exc.kind})
    except Exception:
        connection.send({'error': 'internal_error'})
    finally:
        connection.close()


def execute(payload, *, timeout=DEFAULT_TIMEOUT):
    """Return {'answer': canonical_string} or {'error': short_failure_type}."""
    if type(payload) is not dict or set(payload) != {'representation', 'expression'}:
        return {'error': 'invalid_fields'}
    representation, source = payload['representation'], payload['expression']
    if not isinstance(representation, str) or representation not in {'integer', 'decimal', 'fraction'} or not isinstance(source, str):
        return {'error': 'invalid_fields'}
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        return {'error': 'invalid_timeout'}
    if not source or len(source) > MAX_LENGTH:
        return {'error': 'resource_limit'}
    ctx = mp.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_worker, args=(sender, source, representation), daemon=True)
    try:
        process.start()
        sender.close()
        if not receiver.poll(timeout):
            process.terminate()
            process.join()
            return {'error': 'timeout'}
        try:
            result = receiver.recv()
        except (EOFError, OSError):
            result = {'error': 'worker_failed'}
        process.join()
        return result
    finally:
        receiver.close()
        sender.close()
        if process.is_alive():
            process.terminate()
            process.join()
