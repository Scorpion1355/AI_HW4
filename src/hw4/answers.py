import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

SCALAR = re.compile(r"[+-]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?:\s*/\s*[+-]?\d+)?")

def canonical(value):
    value = value.strip()
    if not SCALAR.fullmatch(value):
        raise ValueError("invalid scalar")
    value = re.sub(r"[ \u00a0\u202f]", "", value).replace(",", ".")
    if "/" in value:
        a, b = value.split("/")
        if "." in a or int(b) == 0:
            raise ValueError("invalid fraction")
        f = Fraction(int(a), int(b))
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    try:
        d = Decimal(value)
        if not d.is_finite(): raise ValueError("nonfinite")
        s = format(d, "f")
        if "." in s: s = s.rstrip("0").rstrip(".")
        return "0" if d == 0 else s.lstrip("+").lstrip("0") if d > 0 and d >= 1 else ("-" + s[1:].lstrip("0") if d <= -1 else s.lstrip("+"))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("invalid scalar") from exc

def extract(text):
    matches = re.findall(r"(?im)^\s*(?:Відповідь|Answer)\s*:\s*([^\r\n]+)\s*$", text)
    if len(matches) != 1: raise ValueError("missing or ambiguous final marker")
    return canonical(matches[0])

def equivalent(a, b):
    return Fraction(canonical(a)) == Fraction(canonical(b))
