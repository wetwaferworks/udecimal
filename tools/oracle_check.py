import sys
from fractions import Fraction


def rne(fr):
    q, r = divmod(fr.numerator, fr.denominator)
    if 2 * r > fr.denominator or (2 * r == fr.denominator and q % 2 != 0):
        q += 1
    return q


def fmt(t, N):
    scale = 100 ** N
    m = abs(t)
    s = f"{m // scale}.{m % scale:0{2 * N}d}"
    return ("-" if t < 0 and m else "") + s


def sat(t, N):
    m = 100 ** (2 * N) - 1
    return max(-m, min(m, t))


def ticks(x, N):
    neg = x.startswith('-')
    ip, fp = x.lstrip('-').split('.')
    t = int(ip) * 100 ** N + int(fp)
    return -t if neg else t


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'cases.txt'
    bad = 0
    n = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            N, a, b, s, d, m, q = line.split()
            N = int(N)
            ta, tb = ticks(a, N), ticks(b, N)
            if tb == 0:
                mx = 100 ** (2 * N) - 1
                dq = 0 if ta == 0 else (-mx if ta < 0 else mx)
            else:
                dq = sat(rne(Fraction(ta * 100 ** N, tb)), N)
            exp = [
                fmt(sat(ta + tb, N), N),
                fmt(sat(ta - tb, N), N),
                fmt(sat(rne(Fraction(ta * tb, 100 ** N)), N), N),
                fmt(dq, N),
            ]
            n += 1
            if exp != [s, d, m, q]:
                bad += 1
                if bad < 8:
                    print('MISMATCH', line, exp)
    print('python cases', n, 'mismatches', bad)
    sys.exit(1 if (bad > 0 or n == 0) else 0)


if __name__ == '__main__':
    main()
