"""Validate the variable explorer’s LaTeX labels and make their plain-text canvas equivalents."""

from __future__ import annotations

import re

# every LaTeX command a symbol or formula may use (all are KaTeX commands)
KNOWN_COMMANDS = frozenset("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau upsilon
phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega
mathrm mathcal mathbf text operatorname overline bar hat tilde dot
frac tfrac dfrac sqrt left right bigl bigr Bigl Bigr partial nabla int sum prod lim exp ln log max min sin cos tan
bmod pmod cdot times pm mp to approx equiv le ge leq geq neq propto infty ll gg quad qquad vert lvert rvert langle
rangle lfloor rfloor lceil rceil ldots cdots prime circ
""".split())
# commands that need a braced argument right after them -> how many braced arguments
_BRACED_ARG_COUNT = {"mathrm": 1, "mathcal": 1, "mathbf": 1, "text": 1, "operatorname": 1, "overline": 1, "bar": 1,
                     "hat": 1, "tilde": 1, "dot": 1, "frac": 2, "tfrac": 2, "dfrac": 2, "sqrt": 1}
# characters that may follow a backslash (spacing commands and escaped braces, underscore, percent)
_DELIMITERS = tuple("().[]") + (r"\vert", r"\{", r"\}", r"\langle", r"\rangle")
_ESCAPED_CHARS = set(",;!: {}_%")


# return syntax problems found in a LaTeX label or formula.
# check braces, paired delimiters, allowed commands, required arguments, and script targets.
# reject table separators and math delimiters so callers can embed the result in Markdown safely.
# this checks a supported syntax subset without running the KaTeX renderer.
def check_tex(tex: str) -> list[str]:
    problems = []
    if not tex or not tex.strip():
        return ["empty"]
    for ch in "|$&#":
        if ch in tex:
            problems.append(f"character {ch!r} (use \\vert for a bar)")
    brace_depth, delimiter_depth, cursor, length = 0, 0, 0, len(tex)
    while cursor < length:
        character = tex[cursor]
        if character == "\\":
            match = re.match(r"[A-Za-z]+", tex[cursor + 1:])
            if match:
                command = match.group(0)
                cursor += 1 + len(command)
                if command not in KNOWN_COMMANDS:
                    problems.append(f"unknown command \\{command}")
                elif command == "left":
                    delimiter_depth += 1
                elif command == "right":
                    if delimiter_depth == 0:
                        problems.append("unpaired \\right")
                    else:
                        delimiter_depth -= 1
                if command in ("left", "right"):
                    if not tex.startswith(_DELIMITERS, cursor):
                        problems.append(f"\\{command} without a delimiter")
                if command in _BRACED_ARG_COUNT:
                    argument_cursor = cursor
                    for _k in range(_BRACED_ARG_COUNT[command]):
                        while argument_cursor < length and tex[argument_cursor] == " ":
                            argument_cursor += 1
                        if argument_cursor >= length or tex[argument_cursor] != "{":
                            problems.append(f"\\{command} needs a braced argument")
                            break
                        _, argument_cursor = _tex_argument(tex, argument_cursor)
                continue
            if cursor + 1 < length and tex[cursor + 1] in _ESCAPED_CHARS:
                cursor += 2
                continue
            problems.append(f"bad escape at {cursor}")
            cursor += 1
            continue
        if character == "{":
            brace_depth += 1
        elif character == "}":
            brace_depth -= 1
            if brace_depth < 0:
                problems.append("unbalanced '}'")
                brace_depth = 0
        elif character in "^_":
            argument_cursor = cursor + 1
            while argument_cursor < length and tex[argument_cursor] == " ":
                argument_cursor += 1
            if argument_cursor >= length or tex[argument_cursor] in "}^_":
                problems.append(f"{character} without a target")
        cursor += 1
    if brace_depth:
        problems.append("unbalanced '{'")
    if delimiter_depth:
        problems.append("unbalanced \\left/\\right")
    return problems


# Unicode label

# Greek commands mapped to Unicode glyphs
_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε", "zeta": "ζ",
          "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
          "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ",
          "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
          "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}
# other commands -> their plain-text glyph or word
_COMMAND_GLYPHS = {"partial": "∂", "nabla": "∇", "int": "∫", "sum": "Σ", "prod": "Π", "cdot": "·", "times": "×",
                   "pm": "±", "mp": "∓", "to": "→", "approx": "≈", "equiv": "≡", "le": "≤", "ge": "≥", "leq": "≤",
                   "geq": "≥", "neq": "≠", "propto": "∝", "infty": "∞", "vert": "|", "lvert": "|", "rvert": "|",
                   "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "ldots": "…",
                   "cdots": "⋯", "prime": "′", "circ": "∘", "bmod": " mod ", "pmod": " mod ", "quad": "  ",
                   "qquad": "   ", "exp": "exp", "ln": "ln", "log": "log", "max": "max", "min": "min", "sin": "sin",
                   "cos": "cos", "tan": "tan", "lim": "lim"}
# characters that have a Unicode superscript form (digits, signs, brackets and n), for ^2, ^-1, ^n
_SUPERSCRIPTS = dict(zip("0123456789+-−=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿ"))
# characters that have a Unicode subscript form (digits, signs and brackets), for _0 ...
# _9
_SUBSCRIPTS = dict(zip("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎"))


# read a braced group, command, or character at s[i].
# skip leading spaces.
# return the argument without outer braces and the next index.
# use brace depth to retain nested groups.
# skip escaped characters.
def _tex_argument(s: str, i: int) -> tuple[str, int]:
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        brace_depth, end = 1, i + 1
        while end < len(s) and brace_depth:
            if s[end] == "\\":
                end = min(end + 2, len(s))
                continue
            brace_depth += {"{": 1, "}": -1}.get(s[end], 0)
            end += 1
        # Keep the remaining label visible while the syntax checker reports an unclosed group.
        content_end = end - 1 if brace_depth == 0 else end
        return s[i + 1:content_end], end
    if s[i] == "\\":
        match = re.match(r"\\([A-Za-z]+|.)", s[i:])
        if match is None:
            return s[i], i + 1
        return match.group(0), i + len(match.group(0))
    return s[i], i + 1


# Parenthesize sums and signed terms so a slash keeps the same grouping as a stacked fraction.
def _fraction_operand(label: str) -> str:
    return f"({label})" if re.search(r"[ +\-−]", label) else label


# convert a LaTeX symbol into a compact plain-text label for a canvas.
# use Greek glyphs, available Unicode scripts, and slash fractions.
# retain unavailable scripts after an underscore or caret.
# ignore math grouping and spacing, then normalize whitespace.
# The canvas shows this plain-text label while its typeset symbol is unavailable.
def to_unicode(tex: str) -> str:
    out, cursor, source = [], 0, tex
    while cursor < len(source):
        character = source[cursor]
        if character == "\\":
            match = re.match(r"\\([A-Za-z]+|.)", source[cursor:])
            if match is None:
                out.append(character)
                break
            command = match.group(1)
            cursor += len(match.group(0))
            if command in _GREEK:
                out.append(_GREEK[command])
            elif command in ("mathrm", "text", "operatorname", "mathbf"):
                argument, cursor = _tex_argument(source, cursor)
                out.append(to_unicode(argument))
            elif command == "mathcal":
                argument, cursor = _tex_argument(source, cursor)
                out.append({"R": "ℛ", "F": "ℱ", "L": "ℒ"}.get(argument, argument))
            elif command in ("overline", "bar"):
                argument, cursor = _tex_argument(source, cursor)
                out.append("⟨" + to_unicode(argument) + "⟩")
            elif command in ("hat", "tilde", "dot"):
                argument, cursor = _tex_argument(source, cursor)
                out.append(to_unicode(argument) + {"hat": "̂", "tilde": "̃", "dot": "̇"}[command])
            elif command in ("frac", "tfrac", "dfrac"):
                numerator, cursor = _tex_argument(source, cursor)
                denominator, cursor = _tex_argument(source, cursor)
                numerator, denominator = to_unicode(numerator), to_unicode(denominator)
                out.append(f"{_fraction_operand(numerator)}/{_fraction_operand(denominator)}")
            elif command == "sqrt":
                argument, cursor = _tex_argument(source, cursor)
                argument = to_unicode(argument)
                out.append("√" + (argument if len(argument) == 1 else f"({argument})"))
            elif command in ("left", "right", "bigl", "bigr", "Bigl", "Bigr"):
                if cursor < len(source) and source[cursor] == ".":
                    cursor += 1
            elif command in _COMMAND_GLYPHS:
                out.append(_COMMAND_GLYPHS[command])
            elif command in (",", ";", ":", " "):
                out.append(" " if command != "," else " ")
            elif command == "!":
                pass
            else:
                out.append(command)
        elif character in "^_":
            argument, cursor = _tex_argument(source, cursor + 1)
            text = to_unicode(argument)
            table = _SUPERSCRIPTS if character == "^" else _SUBSCRIPTS
            if text and all(ch in table for ch in text):
                out.append("".join(table[ch] for ch in text))
            else:
                out.append(("^" if character == "^" else "_") + text)
        elif character in "{} ":
            cursor += 1                                   # TeX spacing comes from commands
        elif character in "+-=":
            previous = "".join(out).rstrip()
            operator = {"-": "−"}.get(character, character)
            out.append(f" {operator} " if previous and previous[-1] not in "(,=±−+_^/" else operator)
            cursor += 1
        else:
            out.append(character)
            cursor += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()
